from __future__ import annotations
from dataclasses import dataclass
import copy, time
import numpy as np

WEIGHTS=np.array([1.,.55,.80,.45,.30])

def route_metrics(g,vehicle_id,customers,trace=False):
    """Independent replay, not the actor's cached state. One sortie per UAV."""
    v=g.inst['vehicles'][vehicle_id];s=v['station'];cur=s;t=0.;load=v['capacity'];battery=v['battery']
    distance=energy=risk=late=0.;violations=[];events=[]
    seen=set()
    for c in customers:
        if not 0<=c<g.n:violations.append('invalid_customer');continue
        if c in seen:violations.append('duplicate_customer')
        seen.add(c);j=g.m+c;q=g.inst['demand'][c]
        en=g.energy(cur,j,v['speed_mps'],load);length=g.distance[cur,j]
        arrival=t+length/(v['speed_mps']*.06);start=max(arrival,g.inst['ready'][c]);finish=start+g.inst['service'][c]
        load-=q;battery-=en;distance+=length;energy+=en;risk+=g.risk[cur,j]
        delay=max(0,(finish if g.cfg['time_window']=='completion' else start)-g.inst['due'][c]);late+=delay
        if load< -1e-8:violations.append('capacity')
        if delay>1e-8:violations.append('time_window')
        if battery<.12*v['battery']-1e-8:violations.append('battery')
        if trace:events.append(dict(customer=c,from_node=int(cur),to_node=j,arrival=arrival,service_start=start,service_finish=finish,payload_after=load,battery_after=battery,leg_energy=en,leg_distance=length,path=g.path(cur,j)))
        cur=j;t=finish
    if customers:
        returned_payload=0. if g.cfg['return_payload']=='zero_paper_mask' else max(load,0.)
        en=g.energy(cur,s,v['speed_mps'],returned_payload);length=g.distance[cur,s]
        distance+=length;energy+=en;risk+=g.risk[cur,s];battery-=en;t+=length/(v['speed_mps']*.06)
        if battery<.12*v['battery']-1e-8:violations.append('return_reserve')
        if trace:events.append(dict(event='return',from_node=int(cur),to_node=s,payload=returned_payload,battery_after=battery,leg_energy=en,leg_distance=length,path=g.path(cur,s)))
    return dict(distance=distance,energy=energy,delay=late,risk=risk,demand=sum(g.inst['demand'][c] for c in seen),duration=t,
                feasible=not violations,violations=sorted(set(violations)),events=events)

def evaluate(g,routes,trace=False):
    if len(routes)!=len(g.inst['vehicles']):raise ValueError('Exactly one route slot per UAV required')
    details=[route_metrics(g,k,r,trace) for k,r in enumerate(routes)]
    flat=[c for route in routes for c in route];unique=set(flat)
    workload=np.zeros(g.m)
    for v,d in zip(g.inst['vehicles'],details):workload[v['station']]+=d['demand']
    cv=float(workload.std()/(workload.mean()+1e-6))
    values=np.array([sum(d[key] for d in details) for key in ['distance','energy','delay','risk']]+[cv])
    missing=g.n-len(unique);duplicates=len(flat)-len(unique)
    violations=missing+duplicates+sum(not d['feasible'] for d in details)
    cost=float(values@WEIGHTS+g.cfg['unserved_penalty']*violations)
    active=[d for d,r in zip(details,routes) if r]
    return dict(cost=cost,distance_km=float(values[0]),energy_model_units=float(values[1]),delay_min=float(values[2]),risk=float(values[3]),station_cv=cv,
                served=len(unique),customers=g.n,served_fraction=len(unique)/g.n,missing=missing,duplicates=duplicates,
                instance_feasible=violations==0,route_feasible_fraction=sum(d['feasible'] for d in active)/len(active) if active else None,
                active_routes=len(active),components_weighted=(values*WEIGHTS).tolist(),violation_penalty=g.cfg['unserved_penalty']*violations,
                total_demand_kg=sum(g.inst['demand']),fleet_capacity_kg=sum(v['capacity'] for v in g.inst['vehicles']),route_details=details)

class RoutingEnv:
    def __init__(self,g):
        self.g=g;self.vs=g.inst['vehicles'];K=len(self.vs)
        self.routes=[[] for _ in self.vs];self.served=np.zeros(g.n,bool);self.active=np.ones(K,bool)
        self.current=np.array([v['station'] for v in self.vs]);self.load=np.array([v['capacity'] for v in self.vs]);self.battery=np.array([v['battery'] for v in self.vs]);self.time=np.zeros(K)
        self.work=np.zeros(g.m);self.turn=0;self.extra_reward=0.

    def mask(self,k):
        g=self.g;v=self.vs[k];nodes=np.arange(g.m,g.m+g.n);cur=self.current[k]
        demand=np.array(g.inst['demand']);vnorm=v['speed_mps']/g.cfg['energy_speed_scale_mps']
        en=g.distance[cur,nodes]/g.cfg['energy_distance_scale_km']/vnorm*(.18+.006*vnorm*vnorm+.035*self.load[k]/5+.020*g.obstacle[cur,nodes])
        return_load=np.zeros(g.n) if g.cfg['return_payload']=='zero_paper_mask' else np.maximum(0,self.load[k]-demand)
        ret=g.distance[nodes,v['station']]/g.cfg['energy_distance_scale_km']/vnorm*(.18+.006*vnorm*vnorm+.035*return_load/5+.020*g.obstacle[nodes,v['station']])
        start=np.maximum(self.time[k]+g.distance[cur,nodes]/(v['speed_mps']*.06),g.inst['ready'])
        finish=start+g.inst['service'] if g.cfg['time_window']=='completion' else start
        return (~self.served)&(demand<=self.load[k]+1e-8)&(en+ret<=self.battery[k]-.12*v['battery']+1e-8)&(finish<=np.array(g.inst['due'])+1e-8)

    def close(self,k):
        if self.routes[k]:
            g=self.g;v=self.vs[k];cur=self.current[k];s=v['station'];load=0 if g.cfg['return_payload']=='zero_paper_mask' else self.load[k]
            en=g.energy(cur,s,v['speed_mps'],load)
            self.extra_reward-=g.distance[cur,s]+.55*en+.45*g.risk[cur,s]
            self.battery[k]-=en;self.time[k]+=g.distance[cur,s]/(v['speed_mps']*.06);self.current[k]=s
        self.active[k]=False

    def next(self):
        if self.served.all():
            for k in np.flatnonzero(self.active):self.close(k)
            return None
        for _ in range(len(self.vs)):
            k=self.turn%len(self.vs);self.turn+=1
            if not self.active[k]:continue
            mask=self.mask(k)
            if mask.any():return k,mask
            self.close(k)
        return None

    def observation(self,k,mask):
        g=self.g;v=self.vs[k];nodes=np.arange(g.m,g.m+g.n);unserved=~self.served
        dyn=np.array([self.battery[k]/v['battery'],self.load[k]/v['capacity'],self.time[k]/300,
                      g.distance[self.current[k],nodes[unserved]].min()/10 if unserved.any() else 0,
                      g.risk[self.current[k],nodes[unserved]].mean() if unserved.any() else 0,
                      float(len(self.routes[k])==0)],np.float32)
        # Station count independent summaries permit evaluation across instance sizes.
        glob=np.array([self.work.mean()/100,self.work.std()/100,self.work.max(initial=0)/100,
                       self.battery.mean()/2.4,self.load.mean()/5,self.served.mean()],np.float32)
        return dict(vehicle=int(k),current=int(self.current[k]),station=int(v['station']),unserved=unserved.copy(),mask=mask.copy(),dynamic=dyn,global_state=glob)

    def step(self,k,c):
        if not self.mask(k)[c]:raise ValueError('Attempted infeasible action')
        g=self.g;v=self.vs[k];cur=self.current[k];j=g.m+c
        en=g.energy(cur,j,v['speed_mps'],self.load[k]);dist=g.distance[cur,j]
        self.time[k]=max(self.time[k]+dist/(v['speed_mps']*.06),g.inst['ready'][c])+g.inst['service'][c]
        self.battery[k]-=en;self.load[k]-=g.inst['demand'][c];self.work[v['station']]+=g.inst['demand'][c]
        self.current[k]=j;self.served[c]=True;self.routes[k].append(int(c))
        return -dist-.55*en-.45*g.risk[cur,j]

def heuristic(g,seed=0,random=False):
    env=RoutingEnv(g);rng=np.random.default_rng(seed)
    while (item:=env.next()) is not None:
        k,mask=item;candidates=np.flatnonzero(mask)
        if random:c=int(rng.choice(candidates))
        else:
            nodes=g.m+candidates;cur=env.current[k]
            c=int(candidates[np.argmin(g.distance[cur,nodes]+.45*g.risk[cur,nodes])])
        env.step(k,c)
    return env.routes

def repair(g,routes,budget=400,seed=0,tc=1.0,tr=.1,alpha=.995):
    start=time.perf_counter();rng=np.random.default_rng(seed);current=copy.deepcopy(routes);best=copy.deepcopy(current)
    cur=evaluate(g,current);best_metric=cur;attempts=accepted=feasible=0;counts={};moves=[]
    # Repair preserves the served customer set; it cannot conceal a capacity deficit.
    expected=sorted(c for route in current for c in route)
    for u in range(budget):
        attempts+=1;kind=['relocate','swap','reinsert','two_opt'][u%4];counts[kind]=counts.get(kind,0)+1
        proposal=copy.deepcopy(current);nonempty=[k for k,r in enumerate(proposal) if r]
        if not nonempty:continue
        a=int(rng.choice(nonempty));changed={a};cross=kind in ['relocate','swap']
        if cross:
            targets=[b for b in range(len(proposal)) if g.inst['vehicles'][a]['station']!=g.inst['vehicles'][b]['station'] and (kind!='swap' or proposal[b])]
            if not targets:continue
            b=int(rng.choice(targets));changed.add(b);i=int(rng.integers(len(proposal[a])))
            if kind=='relocate':
                c=proposal[a].pop(i);proposal[b].insert(int(rng.integers(len(proposal[b])+1)),c)
            else:
                j=int(rng.integers(len(proposal[b])));proposal[a][i],proposal[b][j]=proposal[b][j],proposal[a][i]
        else:
            if len(proposal[a])<2:continue
            i,j=sorted(rng.choice(len(proposal[a]),2,replace=False))
            if kind=='two_opt':proposal[a][i:j+1]=reversed(proposal[a][i:j+1])
            else:proposal[a].insert(int(j),proposal[a].pop(int(i)))
        if any(not route_metrics(g,k,proposal[k])['feasible'] for k in changed):continue
        assert sorted(c for route in proposal for c in route)==expected
        cand=evaluate(g,proposal);feasible+=1;delta=cand['cost']-cur['cost'];temp=(tc if cross else tr)*alpha**u
        ok=delta<=0 or rng.random()<np.exp(-delta/max(temp,1e-12))
        if ok:
            accepted+=1;current=proposal;cur=cand
            if cur['cost']<best_metric['cost']:best=copy.deepcopy(current);best_metric=cur
        moves.append(dict(iteration=u,kind=kind,delta=float(delta),accepted=bool(ok),temperature=temp))
    return best,dict(proposed=attempts,feasible=feasible,accepted=accepted,counts=counts,
                     seconds=time.perf_counter()-start,best_cost=best_metric['cost'],moves=moves)
