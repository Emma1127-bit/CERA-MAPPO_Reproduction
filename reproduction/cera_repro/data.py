from __future__ import annotations
from pathlib import Path
import json, zipfile, urllib.request, datetime
import numpy as np
from shapely.geometry import Polygon, Point

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'solomon': 'https://www.sintef.no/globalassets/project/top/vrptw/solomon/solomon-100.zip',
    'homberger200': 'https://www.sintef.no/globalassets/project/top/vrptw/homberger/200/homberger_200_customer_instances.zip',
    'homberger400': 'https://www.sintef.no/globalassets/project/top/vrptw/homberger/400/homberger_400_customer_instances.zip',
    'homberger600': 'https://www.sintef.no/globalassets/project/top/vrptw/homberger/600/homberger_600_customer_instances.zip',
    'A-n53-k7': 'https://galgos.inf.puc-rio.br/cvrplib/index.php/en/download/instance/20',
    'A-n54-k7': 'https://galgos.inf.puc-rio.br/cvrplib/index.php/en/download/instance/21',
}

def download_sources():
    folder = ROOT/'data/public'; folder.mkdir(parents=True, exist_ok=True)
    records=[]
    for name,url in SOURCES.items():
        dest=folder/(name+('.zip' if name.startswith(('solomon','homberger')) else '.vrp'))
        if not dest.exists():
            req=urllib.request.Request(url,headers={'User-Agent':'Research-reproduction/1.0'})
            with urllib.request.urlopen(req,timeout=120) as response:
                raw=response.read()
            if dest.suffix=='.zip':
                import io
                with zipfile.ZipFile(io.BytesIO(raw)) as z: assert z.testzip() is None
            else: assert b'NODE_COORD_SECTION' in raw
            dest.write_bytes(raw)
        records.append({'name':name,'url':url,'file':str(dest.relative_to(ROOT)),
                        'retrieved_utc':datetime.datetime.fromtimestamp(dest.stat().st_mtime,datetime.timezone.utc).isoformat(),
                        'bytes':dest.stat().st_size})
        print('Public source',name,dest.stat().st_size,flush=True)
    (ROOT/'data/public_sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

def read_base(family, name):
    if family.startswith(('solomon','homberger')):
        with zipfile.ZipFile(ROOT/'data/public'/f'{family}.zip') as z:
            matches=[n for n in z.namelist() if Path(n).stem.lower()==name.lower()]
            assert len(matches)==1,(family,name,matches)
            text=z.read(matches[0]).decode('utf-8-sig',errors='replace')
        rows=[]
        for line in text.splitlines():
            fields=line.split()
            if len(fields)==7:
                try: rows.append([float(v) for v in fields])
                except ValueError: pass
        a=np.array(rows)
        assert a.ndim==2 and len(a)>1 and a[0,0]==0
        return dict(name=name,family=family,xy=a[:,1:3],q=a[:,3],ready=a[:,4],due=a[:,5],service=a[:,6])
    text=(ROOT/'data/public'/f'{name}.vrp').read_text()
    section='';xy={};q={};depots=[]
    for line in text.splitlines():
        line=line.strip()
        if line.endswith('_SECTION'): section=line;continue
        if line in ['EOF','-1']:continue
        a=line.split()
        if section=='NODE_COORD_SECTION':xy[int(a[0])]=[float(x) for x in a[1:3]]
        elif section=='DEMAND_SECTION':q[int(a[0])]=float(a[1])
        elif section=='DEPOT_SECTION':depots.append(int(a[0]))
    order=depots+sorted(set(xy)-set(depots))
    assert len(depots)==1
    return dict(name=name,family='cvrplib',xy=np.array([xy[i] for i in order]),q=np.array([q[i] for i in order]),ready=None,due=None,service=None)

# Every quantity in this dictionary which is absent from the paper is a NEW choice.
DEFAULTS = dict(domain_km=10.0,demand_kg_per_base_unit=0.05,time_min_per_base_unit=0.2,
                station_alpha=0.8,station_offset_km=0.02,coverage=0.08,
                kernel_count=12,kernel_sigma_km=1.2,knn=20,
                energy_distance_scale_km=10.0,energy_speed_scale_mps=12.0,
                energy_payload_scale_kg=5.0,unserved_penalty=20.0,
                return_payload='remaining',time_window='start',
                fleet_mode='paper_single_sortie',energy_unit='normalized_model_unit')

def make_instance(family,name,seed,**changes):
    cfg=DEFAULTS|changes;rng=np.random.default_rng(seed);b=read_base(family,name)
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
    target=cfg['coverage']*cfg['domain_km']**2;polys=[];area=0.;attempts=0
    while area<target-1e-8 and attempts<10000:
        attempts+=1;wh=rng.uniform(.35,1.3,2)
        if wh.prod()>target-area:wh*=np.sqrt((target-area)/wh.prod())
        low=rng.uniform(.05,cfg['domain_km']-wh-.05)
        poly=Polygon([low,low+[wh[0],0],low+wh,low+[0,wh[1]]])
        if any(poly.distance(Point(p))<.03 for p in physical):continue
        if any(poly.distance(p)<.03 for p in polys):continue
        polys.append(poly);area+=poly.area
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
                provenance='new_independent_UAV_extension_of_public_base_case',config=cfg,
                n=n,m=m,stations=stations.tolist(),customers=customers.tolist(),demand=q.tolist(),
                ready=ready.tolist(),due=due.tolist(),service=service.tolist(),
                polygons=[np.array(p.exterior.coords)[:-1].tolist() for p in polys],
                kernels=kernels.tolist(),vehicles=vehicles,coverage=area/cfg['domain_km']**2)

def save_instance(inst,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(inst,indent=2),encoding='utf-8')
