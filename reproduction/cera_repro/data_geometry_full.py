"""Versioned full-experiment geometry; the earlier pilot generator is preserved.

Uses the same public coordinates, seed, coverage target and 30 m exclusion.
Rectangle sizes shrink after repeated placement attempts so dense public node
sets do not force exclusion of a case or a lower no-fly area target.
Rectangle exclusion tests use vectorized Euclidean distances to bounding
boxes. Near the exact 30 m threshold the original GEOS distance is used.
"""
from __future__ import annotations
import numpy as np
from shapely.geometry import Polygon, Point
from .data import DEFAULTS, read_base

def _points_too_close(poly,low,high,physical,clearance=.03):
    gap=np.maximum(np.maximum(low-physical,physical-high),0.)
    distances=np.sqrt(np.sum(gap*gap,axis=1))
    if np.any(distances<clearance-1e-12):return True
    near=np.flatnonzero(np.abs(distances-clearance)<=1e-12)
    return any(poly.distance(Point(physical[i]))<clearance for i in near)

def _rectangles_too_close(poly,low,high,polys,bounds,clearance=.03):
    if not bounds:return False
    boxes=np.asarray(bounds)
    gap=np.maximum(np.maximum(boxes[:,:2]-high,low-boxes[:,2:]),0.)
    distances=np.sqrt(np.sum(gap*gap,axis=1))
    if np.any(distances<clearance-1e-12):return True
    near=np.flatnonzero(np.abs(distances-clearance)<=1e-12)
    return any(poly.distance(polys[i])<clearance for i in near)

def make_instance_full(family,name,seed,**changes):
    cfg=DEFAULTS|dict(geometry_generation='adaptive_rectangles_v1',geometry_implementation='vectorized_bbox_with_GEOS_threshold_fallback',polygon_attempt_limit=60000,polygon_clearance_km=0.03,rectangle_rule='side bounds max(.10,.35*.85**floor(attempt/3000)) and max(.20,1.3*.85**floor(attempt/3000))')|changes;rng=np.random.default_rng(seed);b=read_base(family,name)
    xy=(b['xy']-b['xy'].min(axis=0))/np.maximum(np.ptp(b['xy'],axis=0),1)*cfg['domain_km']
    n=len(xy)-1
    m=5 if n<=100 else {200:6,400:9,600:12}.get(n,5)
    fleet_count=12 if n<=100 else {200:14,400:26,600:40}.get(n,14)
    customers=xy[1:]; centers=customers[rng.choice(n,m-1,replace=False)].copy()
    for _ in range(30):
        labels=np.argmin(((customers[:,None]-centers[None])**2).sum(-1),axis=1)
        new=np.array([customers[labels==k].mean(0) if np.any(labels==k) else centers[k] for k in range(m-1)])
        if np.allclose(new,centers):break
        centers=new
    stations=np.vstack([xy[0],cfg['station_alpha']*centers+(1-cfg['station_alpha'])*xy[0]+rng.uniform(-cfg['station_offset_km'],cfg['station_offset_km'],(m-1,2))])
    physical=np.vstack([stations,customers]);q=b['q'][1:]*cfg['demand_kg_per_base_unit']
    if b['ready'] is not None:
        ready=b['ready'][1:]*cfg['time_min_per_base_unit'];due=b['due'][1:]*cfg['time_min_per_base_unit'];service=b['service'][1:]*cfg['time_min_per_base_unit']
    else:
        near=np.linalg.norm(customers[:,None]-stations[None],axis=2).min(1)
        ready=near/(12*0.06);due=ready+64.;service=np.ones(n)
    # Non-overlapping convex rectangles avoiding all station/customer locations.
    target=cfg['coverage']*cfg['domain_km']**2;polys=[];bounds=[];area=0.;attempts=0
    while area<target-1e-8 and attempts<cfg['polygon_attempt_limit']:
        level=attempts//3000;attempts+=1
        factor=.85**level;wh=rng.uniform(max(.10,.35*factor),max(.20,1.3*factor),2)
        if wh.prod()>target-area:wh*=np.sqrt((target-area)/wh.prod())
        low=rng.uniform(.05,cfg['domain_km']-wh-.05)
        poly=Polygon([low,low+[wh[0],0],low+wh,low+[0,wh[1]]])
        high=low+wh
        if _points_too_close(poly,low,high,physical):continue
        if _rectangles_too_close(poly,low,high,polys,bounds):continue
        polys.append(poly);bounds.append(poly.bounds);area+=poly.area
    assert area>=target-1e-8,'Could not construct requested no-fly coverage'
    kernels=rng.uniform(0,cfg['domain_km'],(cfg['kernel_count'],2))
    # Fleet is assigned proportionately to nearest-station demand, with >=1 per station.
    assignment=np.argmin(np.linalg.norm(customers[:,None]-stations[None],axis=2),axis=1)
    masses=np.bincount(assignment,weights=q,minlength=m)
    counts=np.ones(m,dtype=int)
    for _ in range(fleet_count-m):counts[np.argmax(masses/(counts+1))]+=1
    vehicles=[]
    for s,count in enumerate(counts):
        for k in range(count):
            medium=(k%2==1)
            vehicles.append({'station':s,'capacity':5.0 if medium else 2.5,'battery':2.4 if medium else 1.2,'speed_mps':16.0 if medium else 12.0})
    if cfg['fleet_mode']=='capacity_sufficient_control':
        # Explicit counterfactual; never used silently in the manuscript-like run.
        for s in range(m):
            cap=sum(v['capacity'] for v in vehicles if v['station']==s)
            while cap<1.5*masses[s]:
                vehicles.append({'station':s,'capacity':5.,'battery':2.4,'speed_mps':16.});cap+=5
    return dict(id=f'{name}_overlay_{seed}_{cfg["fleet_mode"]}_{cfg["time_window"]}_{cfg["return_payload"]}',base_name=name,family=family,seed=int(seed),
                provenance='new_independent_full_geometry_UAV_extension_of_public_base_case',config=cfg,
                n=n,m=m,stations=stations.tolist(),customers=customers.tolist(),demand=q.tolist(),
                ready=ready.tolist(),due=due.tolist(),service=service.tolist(),
                polygons=[np.array(p.exterior.coords)[:-1].tolist() for p in polys],
                kernels=kernels.tolist(),vehicles=vehicles,coverage=area/cfg['domain_km']**2)
