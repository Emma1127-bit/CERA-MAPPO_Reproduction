"""Operating-record construction, paired strict diagnostics, and lazy graph caching."""
from __future__ import annotations
import json,pickle,re,urllib.request,zipfile
from collections import OrderedDict
from pathlib import Path
from .data import ROOT,save_instance,read_base
from .data_geometry_full import make_instance_full
from .graph import CorridorGraph
import numpy as np

FULL=ROOT/'runs/full_20261003'
FAMILIES={'solomon':(224,56,56),'homberger':(300,60,60),'cvrplib':(200,50,50)}

def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');temp.replace(path)

def _zip_names(family):
    with zipfile.ZipFile(ROOT/'data/public'/f'{family}.zip') as z:
        names=sorted({Path(n).stem.lower() for n in z.namelist() if Path(n).suffix.lower()=='.txt'})
    return names

def selected_bases():
    # Selection uses only public identifiers and sizes, never algorithm outcomes.
    sol=[('solomon',n) for n in _zip_names('solomon')]
    assert len(sol)==56
    hom=[]
    for family in ['homberger200','homberger400','homberger600']:
        names=_zip_names(family)
        assert len(names)==60
        indexes=np.linspace(0,len(names)-1,20).round().astype(int)
        hom.extend((family,names[i]) for i in indexes)
    candidates=json.loads((ROOT/'data/cvrplib_candidates.json').read_text(encoding='utf8'))
    candidates=sorted(candidates,key=lambda x:x[0])
    indexes=np.linspace(0,len(candidates)-1,50).round().astype(int)
    assert len(set(indexes))==50
    cv=[('cvrplib',candidates[i][0]) for i in indexes]
    return {'solomon':sol,'homberger':hom,'cvrplib':cv}

def download_cvrplib_selected():
    import concurrent.futures,time
    candidates=json.loads((ROOT/'data/cvrplib_candidates.json').read_text(encoding='utf8'))
    urls={name:'https://galgos.inf.puc-rio.br'+url for name,url,n in candidates}
    bases=selected_bases()['cvrplib'];records=[]
    def one(pair):
        _,name=pair;dest=ROOT/'data/public'/f'{name}.vrp';url=urls[name]
        if not dest.exists():
            for attempt in range(5):
                try:
                    raw=urllib.request.urlopen(url,timeout=45).read()
                    assert b'NODE_COORD_SECTION' in raw and b'DEMAND_SECTION' in raw
                    tmp=dest.with_suffix('.tmp');tmp.write_bytes(raw);tmp.replace(dest);break
                except Exception:
                    if attempt==4:raise
                    time.sleep(1+attempt)
        return dict(name=name,url=url,bytes=dest.stat().st_size,source='official_CVRPLIB')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(one,bases):records.append(r);print('PUBLIC_CVRPLIB',r['name'],r['bytes'],flush=True)
    save_json(FULL/'public_sources.json',records)

def _capacity(name):
    text=(ROOT/'data/public'/f'{name}.vrp').read_text()
    match=re.search(r'(?m)^\s*CAPACITY\s*:\s*([\d.]+)',text)
    if not match:raise ValueError('Public base capacity missing: '+name)
    return float(match.group(1))

def make_full_record(family,name,seed,coverage,track='corrected'):
    inst=make_instance_full(family,name,seed,coverage=coverage,fleet_mode='paper_single_sortie',time_window='start',return_payload='remaining',kernel_count={200:16,400:22,600:28}.get(len(read_base(family,name)['q'])-1,14 if family=='cvrplib' else 12))
    inst['config']['experiment_protocol']='full_20261003_v2'
    if track=='literal_mask_diagnostic':
        inst['config'].update(time_window='completion',return_payload='zero_paper_mask',track=track)
    elif track=='corrected':
        # CVRP demand units vary across published families. Map the public
        # vehicle capacity to a 5 kg medium UAV capacity, without outcome fitting.
        if family=='cvrplib':
            capacity=_capacity(name);base=read_base(family,name)
            inst['demand']=(base['q'][1:]*5.0/capacity).tolist()
            inst['config']['demand_kg_per_base_unit']=5.0/capacity
            inst['config']['public_base_capacity']=capacity
            inst['config']['demand_conversion']='public_demand * 5 kg / public_vehicle_capacity'
        else:inst['config']['demand_conversion']='public_demand * 0.05 kg'
        customers=np.asarray(inst['customers']);stations=np.asarray(inst['stations'])
        assign=np.linalg.norm(customers[:,None]-stations[None],axis=2).argmin(1)
        masses=np.bincount(assign,weights=inst['demand'],minlength=inst['m'])
        for s in range(inst['m']):
            cap=sum(v['capacity'] for v in inst['vehicles'] if v['station']==s)
            while cap<1.5*masses[s]-1e-8:
                inst['vehicles'].append(dict(station=s,capacity=5.0,battery=2.4,speed_mps=16.0));cap+=5.0
        inst['config'].update(fleet_mode='capacity_sufficient_control',track=track,fleet_rule='retain initial classes; add 5 kg vehicles until each nearest-station cluster has >=1.5 times demand capacity')
    else:raise ValueError(track)
    inst['id']=f'{family}_{name}_full_{seed}_{track}'
    inst['provenance']='new_frozen_operating_record_not_recovered_original_record'
    return inst

def prepare_records():
    manifest_path=FULL/'data_manifest.json'
    if manifest_path.exists():return json.loads(manifest_path.read_text(encoding='utf8'))
    bases=selected_bases();manifest=dict(protocol='full_20261003_v2',base_selection='All 56 Solomon cases; 20 evenly spaced lexicographic Homberger IDs per size; 50 evenly spaced lexicographic A/B/P/X CVRPLIB IDs with 50–200 customers',
        split_unit='operating instance; base geometry may recur with independent configurations; not unseen-geography validation',families={},strict_diagnostics=[])
    for f_index,(label,pairs) in enumerate(bases.items()):
        train_count,val_count,test_count=FAMILIES[label];level_count=train_count//len(pairs)
        low,high={'solomon':(.05,.14),'homberger':(.08,.18),'cvrplib':(.05,.16)}[label]
        levels=np.linspace(low,high,level_count)
        splits={'training':[],'validation':[],'test':[]}
        for split_index,split in enumerate(splits):
            count={'training':train_count,'validation':val_count,'test':test_count}[split]
            for i in range(count):
                family,name=pairs[i%len(pairs)]
                coverage=float(levels[i//len(pairs)]) if split=='training' else float(low+(high-low)*np.random.default_rng(880000+f_index*1000+split_index*100+i).random())
                seed=930000+f_index*10000+split_index*2000+i
                inst=make_full_record(family,name,seed,coverage)
                path=FULL/'instances'/f'{inst["id"]}.json';save_instance(inst,path)
                row=dict(id=inst['id'],family=family,base_name=name,customers=inst['n'],stations=inst['m'],coverage=inst['coverage'],path=path.relative_to(FULL).as_posix())
                splits[split].append(row)
                if split=='test':
                    strict=make_full_record(family,name,seed,coverage,'literal_mask_diagnostic')
                    p=FULL/'instances'/f'{strict["id"]}.json';save_instance(strict,p)
                    manifest['strict_diagnostics'].append(dict(id=strict['id'],family=family,base_name=name,customers=strict['n'],stations=strict['m'],coverage=strict['coverage'],path=p.relative_to(FULL).as_posix()))
                if i%25==0:print('OPERATING_RECORD',label,split,i+1,'/',count,flush=True)
        manifest['families'][label]=splits
    all_rows=[r for f in manifest['families'].values() for split in f.values() for r in split]
    assert len({r['id'] for r in all_rows})==1056
    manifest['corrected_operating_records']=len(all_rows)
    manifest['strict_test_records']=len(manifest['strict_diagnostics'])
    assert manifest['strict_test_records']==166
    save_json(manifest_path,manifest);return manifest

class GraphPool:
    """Load cached graphs from the verified dataset or build them from the instance records."""
    def __init__(self,rows,root=FULL,cache_size=6):
        self.rows=list(rows);self.root=Path(root);self.cache_size=cache_size;self.cache=OrderedDict()
        (self.root/'graph_cache').mkdir(parents=True,exist_ok=True)
    def __len__(self):return len(self.rows)
    def _read_instance(self, row):
        root = self.root.resolve()
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Instance path escapes the dataset directory')
        instance = json.loads(path.read_text(encoding='utf8'))
        attributes = dict(id=instance['id'], family=instance['family'], base_name=instance['base_name'],
                          customers=instance['n'], stations=instance['m'], coverage=instance['coverage'])
        if attributes != {key: row[key] for key in attributes}:
            raise ValueError('Instance properties do not match its catalogue entry')
        return instance

    def record_instances(self):
        return [self._read_instance(row) for row in self.rows]

    def record_manifest(self):
        from .training_full import instance_manifest
        return [instance_manifest(instance) for instance in self.record_instances()]
    def __getitem__(self,i):
        if isinstance(i,slice):return [self[j] for j in range(*i.indices(len(self)))]
        i=int(i)
        if not 0<=i<len(self):raise IndexError(i)
        if i in self.cache:self.cache.move_to_end(i);return self.cache[i]
        row=self.rows[i];p=self.root/'graph_cache'/f'{row["id"]}.pkl'
        inst = self._read_instance(row)
        if p.exists():
            with p.open('rb') as f:g=pickle.load(f)
            if canonical(g.inst) != canonical(inst):
                raise ValueError('Cached graph input differs from the instance')
        else:
            g=CorridorGraph(inst);tmp=p.with_suffix('.tmp')
            with tmp.open('wb') as f:pickle.dump(g,f,pickle.HIGHEST_PROTOCOL)
            tmp.replace(p)
        self.cache[i]=g
        while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return g
