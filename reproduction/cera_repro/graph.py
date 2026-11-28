from __future__ import annotations
import time
import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

class CorridorGraph:
    def __init__(self,inst):
        start=time.perf_counter();self.inst=inst;self.n=inst['n'];self.m=inst['m'];self.cfg=inst['config']
        self.xy=np.vstack([inst['stations'],inst['customers'],*[p for p in inst['polygons']]])
        self.polys=[Polygon(p) for p in inst['polygons']];N=len(self.xy)
        direct=np.linalg.norm(self.xy[:,None]-self.xy[None],axis=2)
        ii,jj=np.triu_indices(N,1);segs=shapely.linestrings(np.stack([self.xy[ii],self.xy[jj]],axis=1))
        blocked=np.zeros(len(ii),dtype=bool)
        for poly in self.polys:
            # Boundary tangency is allowed; penetrating the interior is forbidden.
            blocked |= shapely.relate_pattern(segs,poly,'T********')
        visible=np.ones((N,N),bool);visible[ii[blocked],jj[blocked]]=False;visible[jj[blocked],ii[blocked]]=False
        np.fill_diagonal(visible,False)
        weights=np.where(visible,np.maximum(direct,1e-10),0.)
        self.distance,self.pred=dijkstra(csr_matrix(weights),directed=False,return_predecessors=True)
        assert np.isfinite(self.distance).all(),'Disconnected corridor graph'
        self.detour=(self.distance>direct*1.05+1e-8).astype(float)
        # Integrate risk on visibility edges, then sum along each chosen shortest path.
        points=(self.xy[ii,None,:]*(1-np.linspace(0,1,5)[None,:,None])+self.xy[jj,None,:]*np.linspace(0,1,5)[None,:,None])
        risk,obstacle=self.fields(points.reshape(-1,2));edge_r=np.zeros((N,N));edge_o=np.zeros((N,N))
        edge_r[ii,jj]=risk.reshape(-1,5).mean(1);edge_o[ii,jj]=obstacle.reshape(-1,5).mean(1)
        edge_r+=edge_r.T;edge_o+=edge_o.T
        self.risk=np.zeros((N,N));self.obstacle=np.zeros((N,N))
        for source in range(N):
            acc_r=np.zeros(N);acc_o=np.zeros(N)
            for j in np.argsort(self.distance[source])[1:]:
                parent=self.pred[source,j]
                if parent<0:continue
                acc_r[j]=acc_r[parent]+direct[parent,j]*edge_r[parent,j]
                acc_o[j]=acc_o[parent]+direct[parent,j]*edge_o[parent,j]
            self.risk[source]=acc_r/np.maximum(self.distance[source],1e-10)
            self.obstacle[source]=acc_o/np.maximum(self.distance[source],1e-10)
        adjacency=np.zeros((N,N),bool)
        for i in range(N):adjacency[i,np.argsort(self.distance[i])[:self.cfg['knn']+1]]=True
        adjacency[:self.m,self.m:self.m+self.n]=True;adjacency[self.m:self.m+self.n,:self.m]=True
        self.adjacency=adjacency
        self.nodes=np.zeros((N,11),np.float32);self.nodes[:,:2]=self.xy/self.cfg['domain_km']
        sl=slice(self.m,self.m+self.n)
        self.nodes[sl,2]=np.array(inst['demand'])/5;self.nodes[:self.m,3]=1;self.nodes[sl,4]=1
        self.nodes[sl,5]=np.array(inst['ready'])/300;self.nodes[sl,6]=np.array(inst['due'])/300;self.nodes[sl,7]=np.array(inst['service'])/30
        local,obs=self.fields(self.xy);self.nodes[:,8]=local;self.nodes[:,9]=obs
        # Fixed, a priori normalization scales; no test-set fitted statistics.
        self.edges=np.stack([self.distance/10,self.distance/(12*.06)/30,self.energy_matrix(12,2.5),self.risk,self.detour],axis=-1).astype(np.float32)
        self.preprocess_seconds=time.perf_counter()-start

    def fields(self,points):
        centers=np.array(self.inst['kernels']);sig=self.cfg['kernel_sigma_km']
        r=np.exp(-((points[:,None]-centers)**2).sum(-1)/(2*sig**2)).mean(1)
        if self.polys:
            ds=np.stack([shapely.distance(shapely.points(points),p) for p in self.polys],axis=1)
            o=np.exp(-ds.min(1)**2/(2*.5**2))
        else:o=np.zeros(len(points))
        return .7*r+.3*o,o

    def energy_matrix(self,speed,payload):
        v=speed/self.cfg['energy_speed_scale_mps'];w=np.maximum(np.asarray(payload),0)/self.cfg['energy_payload_scale_kg']
        return self.distance/self.cfg['energy_distance_scale_km']/v*(.18+.006*v*v+.035*w+.020*self.obstacle)

    def energy(self,i,j,speed,payload):
        # Infeasible soft-constraint trajectories retain a negative residual
        # capacity for violation accounting, but cannot carry negative mass.
        v=speed/self.cfg['energy_speed_scale_mps'];w=max(float(payload),0.)/self.cfg['energy_payload_scale_kg']
        return self.distance[i,j]/self.cfg['energy_distance_scale_km']/v*(.18+.006*v*v+.035*w+.020*self.obstacle[i,j])

    def path(self,i,j):
        if i==j:return [i]
        route=[j]
        while route[-1]!=i:
            parent=int(self.pred[i,route[-1]])
            if parent<0:raise ValueError('No path')
            route.append(parent)
            if len(route)>len(self.xy):raise ValueError('Predecessor loop')
        return route[::-1]
