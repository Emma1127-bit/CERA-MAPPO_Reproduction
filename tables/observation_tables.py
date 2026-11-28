"""Format native validation, memory, graph and repair observations as LaTeX tables."""
from __future__ import annotations
import math

import result_tables as P

FAMILIES={'solomon':56,'homberger':60,'cvrplib':50}
ARCHITECTURES=('cera_full','am_marl','hcv_attention')
SEEDS=tuple(range(2026,2031));EPOCHS=(50,150,300,420,500)
NATIVE_REPAIR={'solomon':400,'homberger':800,'cvrplib':500}
SHARED=dict(NATIVE_REPAIR);ORDINARY={'solomon':300,'homberger':700,'cvrplib':500}
DRL='DRL_LS_adaptation'
METHODS=('OR_Tools_corridor_adaptation','ACO_corridor_adaptation','nearest_feasible','random_feasible',
         'AM_MARL_adaptation','heterogeneous_fleet_attention_adaptation',DRL,'CERA_full_reimplementation')
EXT_METHODS=('CERA_full_reimplementation',DRL,'OR_Tools_corridor_adaptation','ACO_corridor_adaptation')
KINDS=('relocate','swap','reinsert','two_opt')
RESOURCE_FIELDS=('process_rss_peak_observed_bytes','cuda_allocated_peak_bytes','cuda_reserved_peak_bytes','cuda_driver_device_peak_observed_bytes')
RESOURCE_LABELS=('Process RSS','CUDA allocated','CUDA reserved','CUDA driver device')
KIND_METRICS=('proposed','feasible','accepted','unscored_or_infeasible','feasible_rejections','accepted_uphill_moves','accepted_delta_sum',
              'feasible_per_proposed','accepted_per_proposed','accepted_per_feasible')
OVERALL_METRICS=(*KIND_METRICS,'before_cost','best_cost','best_output_cost_reduction','seconds')


def require(ok,message):
    if not ok:raise ValueError('additional table presentation: '+message)


def whole(P,value):
    n=P.number(value);require(n==int(n),'integral count required');return int(n)


def validation_projection(rows,lineage,P):
    """Exact Fig6 raw22500 schema; descriptive five-seed mean/sample SD only."""
    jobs={f'{f}/{v}/seed_{s}' for f in FAMILIES for v in ARCHITECTURES for s in SEEDS}
    require(set(lineage)==jobs,'entire original Fig6 main45 lineage required')
    for key,entry in lineage.items():
        family,variant,_=key.split('/')
        require(entry.get('rows')==500 and entry.get('first_epoch')==1 and entry.get('last_epoch')==500
                and entry.get('metric')=='validation_cost' and entry.get('native_validation_repair_moves')==(NATIVE_REPAIR[family] if variant=='cera_full' else 0)
                and all(type(entry.get(name)) is int for name in ('rows','first_epoch','last_epoch','native_validation_repair_moves')),
                'Fig6 metric/native repair/complete500 lineage differs')
    fields={'family','variant','seed','epoch','validation_cost'}
    seen=set();selected={}
    for row in rows:
        require(set(row)==fields,'original Fig6 validation_cost CSV schema required; no test/best columns')
        f,v=row['family'],row['variant'];s,e=whole(P,row['seed']),whole(P,row['epoch'])
        require(f in FAMILIES and v in ARCHITECTURES and s in SEEDS and 1<=e<=500,'foreign validation cell')
        key=(f,v,s,e);require(key not in seen,'duplicate original epoch');seen.add(key)
        cost=P.number(row['validation_cost'])
        if e in EPOCHS:selected[key]=cost
    require(len(seen)==22500,'all45 original500 epoch values required before selecting fixed display epochs')
    result=[]
    for f in FAMILIES:
        for v in ARCHITECTURES:
            for e in EPOCHS:
                values=[selected[f,v,s,e] for s in SEEDS];mean=math.fsum(values)/5
                sd=math.sqrt(math.fsum((x-mean)**2 for x in values)/4)
                result.append(dict(family=f,variant=v,epoch=e,mean=mean,sample_sd=sd,seeds=5,
                    metric='original_per_epoch_validation_cost',native_validation_repair_moves=NATIVE_REPAIR[f] if v=='cera_full' else 0))
    return result


def memory_projection(rows,P):
    expected={(size,m,p) for size in (800,1000) for m in EXT_METHODS for p in ('native','shared')};found={};result=[]
    for row in rows:
        size=whole(P,row['scale_customers']);key=(size,row['method'],row['pipeline'])
        require(key in expected and key not in found and row['phase']=='scalability' and row['family']=='homberger' and row['preference']=='base',
                'exact original sixteen stress memory groups required')
        require(whole(P,row['operating_instances'])==6 and whole(P,row['seeds_per_instance'])==5 and whole(P,row['evaluated_seed_records'])==30
                and whole(P,row['execution_error_records'])==0,'stress six-case/five-seed denominator differs')
        found[key]=row
        for scope in ('pipeline','all_stages'):
            for metric,label in zip(RESOURCE_FIELDS,RESOURCE_LABELS):
                prefix=scope+'_'+metric;mean=P.number(row[prefix+'_mean'],True);maximum=P.number(row[prefix+'_max_observed_across_seed_records'],True)
                cases=whole(P,row[prefix+'_defined_cases']);seeds=whole(P,row[prefix+'_defined_seed_records'])
                require(0<=cases<=6 and cases<=seeds<=5*cases,'resource coverage differs')
                require((mean is None and maximum is None and cases==seeds==0) or
                        (mean is not None and maximum is not None and 0<=mean<=maximum and cases>0),'unmeasured memory must stay null; mean is not maximum')
                result.append(dict(customers=size,method=key[1],pipeline=key[2],scope=scope,metric=metric,metric_label=label,
                    mean_MiB=mean/2**20 if mean is not None else None,max_observed_MiB=maximum/2**20 if maximum is not None else None,
                    defined_cases=cases,defined_seed_records=seeds,process_tree_or_system_hard_bound=False))
    require(set(found)==expected,'missing or foreign stress memory group')
    return result


def fresh_geometry_projection(records,P):
    """Optional original de749 profile_one schema, independent of stress N."""
    if records is None:return None
    result=[];seen=set();counts={family:0 for family in FAMILIES}
    for row in records:
        case,family=row['id'],row['dataset_family'];require(family in FAMILIES and case not in seen,'fresh166 duplicate/foreign identity');seen.add(case);counts[family]+=1
        require(row.get('fake_constructor_fixture') is False and row.get('pickle_loaded') is False and row.get('graph_pool_used') is False
                and row.get('graph_cache_written') is False,'original true fresh-constructor measurement scope required')
        g=row['geometry'];c,s,h,n,pairs=(whole(P,g[name]) for name in ('customers','stations','obstacle_vertices','all_graph_nodes','dense_ordered_pairs'))
        adjacency=whole(P,g['adjacency_true_entries_including_diagonal'])
        require(c>0 and s>0 and h>=0 and n==s+c+h and pairs==n*n and n<=adjacency<=pairs and g['node_feature_count']==11 and g['edge_feature_count']==5,
                'dense S+C+H geometry differs; never substitute customer-only or sparse edge counts')
        rss=P.number(row['rss'].get('sampled_peak_rss_bytes'),True)
        require(rss is None or rss>=0,'negative constructor process RSS')
        wall=P.number(row['stages']['fresh_constructor']['wall_seconds']);native=P.number(row['fresh_native_preprocess_seconds'])
        require(wall>=0 and native>=0,'negative fresh timing')
        result.append(dict(id=case,family=family,customers=c,stations=s,obstacle_vertices=h,all_graph_nodes=n,dense_ordered_pairs=pairs,
            adjacency_true_entries_including_diagonal=adjacency,observed_process_RSS_MiB=rss/2**20 if rss is not None else None,
            constructor_wall_seconds=wall,native_preprocess_seconds=native,stress_graph_node_count_inferred=False))
    require(counts==FAMILIES and len(result)==166,'all166 corrected fresh metadata required')
    return result


def repair_projection(rows,kind_rows,P):
    expected={('shared',f,m) for f in FAMILIES for m in METHODS}|{('ordinary',f,DRL) for f in FAMILIES}
    allsets=[]
    for source,kind in ((rows,False),(kind_rows,True)):
        wanted={(*key,k) for key in expected for k in KINDS} if kind else expected;found={}
        for row in source:
            key=(row['repair'],row['family'],row['method'])+((row['kind'],) if kind else ())
            require(key in wanted and key not in found,'repair27/kind108 group identity differs')
            count=FAMILIES[key[1]]
            require(whole(P,row['operating_instances'])==count and whole(P,row['seeds_per_instance'])==5,'repair full case/five-seed denominator differs')
            if kind:require(not any(name.startswith(('before_cost','best_cost','best_output_cost_reduction','seconds','gain_share')) for name in row),
                            'per-kind costs/time/gain attribution is absent from the original exporter')
            budget=(SHARED if key[0]=='shared' else ORDINARY)[key[1]]/(4 if kind else 1)
            for name in KIND_METRICS if kind else OVERALL_METRICS:
                mean=P.number(row[name+'_mean'],True);sd=P.number(row[name+'_sd_between_cases'],True)
                cases=whole(P,row[name+'_defined_cases']);seeds=whole(P,row[name+'_defined_seed_records'])
                require(0<=cases<=count and cases<=seeds<=cases*5,'repair metric defined denominators invalid')
                if name!='accepted_per_feasible':require(mean is not None and sd is not None and cases==count and seeds==count*5,'nonnullable repair metric missing')
                else:require((mean is None and sd is None and cases==seeds==0) or (mean is not None and cases>0),'undefined A/F must stay null')
                require((cases<2 and sd is None) or (cases>=2 and sd is not None),'sample SD requires at least two defined case means')
                require(sd is None or sd>=0,'negative repair case SD')
                if name not in ('accepted_delta_sum','best_output_cost_reduction'):require(mean is None or mean>=0,'negative nonnegative repair metric')
                if name.endswith('_per_proposed') or name=='accepted_per_feasible':require(mean is None or mean<=1,'repair rate outside [0,1]')
            p,f,a=(P.number(row[name+'_mean']) for name in ('proposed','feasible','accepted'))
            require(math.isclose(p,budget,abs_tol=1e-7) and P.number(row['proposed_sd_between_cases'])==0 and 0<=a<=f<=p,'fixed P budget and F/A bounds differ')
            require((f==0)==(P.number(row['accepted_per_feasible_mean'],True) is None),'all-F0 A/F must remain undefined, and positive F must retain defined rates')
            for name,target in (('unscored_or_infeasible',p-f),('feasible_rejections',f-a),('feasible_per_proposed',f/p),('accepted_per_proposed',a/p)):
                require(math.isclose(P.number(row[name+'_mean']),target,abs_tol=1e-7,rel_tol=1e-9),'repair source accounting differs')
            require(P.number(row['accepted_uphill_moves_mean'])<=a,'accepted uphill count exceeds accepted')
            if not kind:
                before,best,change=(P.number(row[name+'_mean']) for name in ('before_cost','best_cost','best_output_cost_reduction'))
                require(best<=before+1e-7 and math.isclose(change,before-best,rel_tol=1e-8,abs_tol=1e-7),'source record.before/diag.best outcome accounting differs')
            found[key]=row
        require(set(found)==wanted,'complete repair27/kind108 required')
        allsets.append(found)
    for key,row in allsets[0].items():
        for name in KIND_METRICS[:7]:
            total=math.fsum(P.number(allsets[1][(*key,kind)][name+'_mean']) for kind in KINDS)
            require(math.isclose(total,P.number(row[name+'_mean']),rel_tol=1e-8,abs_tol=1e-7),'kind mean counts/delta ledger does not sum to original overall')
    return tuple(allsets)


def nullable_mean_sd(P,row,name,scale=1.,digits=2):
    mean=P.number(row[name+'_mean'],True);sd=P.number(row[name+'_sd_between_cases'],True)
    if mean is None:return P.MISSING
    if sd is None:return '$'+P.fmt(mean,digits,scale)+r' \pm \mathrm{n/a}$'
    return '$'+P.fmt(mean,digits,scale)+r' \pm '+P.fmt(sd,digits,scale)+'$'


def repair_labels(P,family,method,repair):
    family_label=r'\shortstack{'+P.tex(P.DISPLAY[family].removesuffix('-UAV'))+r'-\\UAV}'
    label=P.DISPLAY[method]
    if label.endswith(' adaptation'):label=r'\shortstack{'+P.tex(label.removesuffix(' adaptation'))+r'\\adaptation}'
    else:label=P.tex(label)
    return [family_label,label,repair]


def build_tables(validation_rows,validation_lineage,stress_summary,repair_summary,repair_kind_summary,*,fresh_records=None,simulation=False):
    validation=validation_projection(validation_rows,validation_lineage,P);memory=memory_projection(stress_summary,P)
    repairs,kinds=repair_projection(repair_summary,repair_kind_summary,P);fresh=fresh_geometry_projection(fresh_records,P);output={}
    selected={(r['family'],r['variant'],r['epoch']):r for r in validation};rows=[]
    names={'cera_full':'CERA native','am_marl':'AM adaptation','hcv_attention':'HCV attention'}
    for family in FAMILIES:
        for variant in ARCHITECTURES:
            rows.append([P.tex(P.DISPLAY[family]),P.tex(names[variant]),*[f"${selected[family,variant,e]['mean']:.2f} \\pm {selected[family,variant,e]['sample_sd']:.2f}$" for e in EPOCHS]])
    output['Table14_native_validation.tex']=P.tabular('Native validation cost at five fixed training epochs.','tab:convergence_quant',
        ['Family','Architecture',*[str(e) for e in EPOCHS]],rows,
        note='All45 original main jobs, five training seeds per family/architecture, and complete500-epoch validation_cost trajectories. Cells are five-seed mean plus/minus one sample SD(ddof1), not confidence intervals. Fixed epochs50/150/300/420/500 are not test costs, validation-best checkpoints or running minima. Original CERA greedy native validation includes400/800/500 repair proposals per instance for Solomon/Homberger/CVRPLIB; AM and HCV native validation uses zero. Architecture procedures therefore retain their original native repair distinction.',simulation=simulation)
    for scope,name in (('pipeline','Table16_stress_memory.tex'),('all_stages','S_stress_all_stages_memory.tex')):
        index={(r['customers'],r['method'],r['pipeline'],r['metric']):r for r in memory if r['scope']==scope};rows=[]
        for size in (800,1000):
            for method in EXT_METHODS:
                for view in ('native','shared'):
                    values=[]
                    for metric in RESOURCE_FIELDS:
                        row=index[size,method,view,metric]
                        values.append(r'\shortstack{'+P.fmt(row['mean_MiB'],nullable=True)+' / '+P.fmt(row['max_observed_MiB'],nullable=True)+r'\\'+str(row['defined_cases'])+' / '+str(row['defined_seed_records'])+'}')
                    rows.append([str(size),P.tex(P.DISPLAY[method]),view,*values])
        output[name]=P.tabular('Stress memory observations: '+scope.replace('_',' ')+' scope.','tab:memscope' if scope=='pipeline' else 'tab:supp_mem_all_stages',
            ['Customers','Method','View',*[r'\shortstack{'+P.tex(label)+r' (MiB)\\mean / max; cases / records}' for label in RESOURCE_LABELS]],rows,
            note='Each cell shows the original mean observed peak / maximum observed across defined seed records, followed by defined case / seed-record counts. Six cases per size and five seeds per case; means average seeds within cases then cases. Bytes convert once to MiB(2^20 bytes). RSS is sampled process RSS, not a process-tree high-water bound. CUDA allocated, reserved and whole-device driver observations differ; driver use may include other processes. Unmeasured values remain dashes, not zeros. Native/shared reuse work and are not added. Dense graph geometry is separately measured on166 corrected test instances; no stress node count or sparse-memory estimate is inferred.',simulation=simulation)
    rows=[];rate_rows=[];outcome_rows=[];acceptance_rows=[]
    for key,row in sorted(repairs.items()):
        repair,family,method=key;base=repair_labels(P,family,method,repair)
        ratio=nullable_mean_sd(P,row,'accepted_per_feasible',100.,1)
        rows.append([*base,str(int(P.number(row['proposed_mean']))),*[nullable_mean_sd(P,row,n,1.,1) for n in ('feasible','accepted','unscored_or_infeasible','feasible_rejections')],ratio])
        rate_rows.append([*base,*[nullable_mean_sd(P,row,n,100.,1) for n in ('feasible_per_proposed','accepted_per_proposed','accepted_per_feasible')],
            str(whole(P,row['accepted_per_feasible_defined_cases']))+' / '+str(whole(P,row['accepted_per_feasible_defined_seed_records']))])
        outcome_rows.append([*base,*[nullable_mean_sd(P,row,n) for n in ('before_cost','best_cost','best_output_cost_reduction')]])
        acceptance_rows.append([*base,*[nullable_mean_sd(P,row,n) for n in ('seconds','accepted_delta_sum','accepted_uphill_moves')]])
    output['Table22_repair_accounting.tex']=P.tabular('Proposal accounting for all original main-control repair calls.','tab:operator_diag',
        ['Family','Method','Repair','$P$','$F$','$A$',r'\shortstack{Unscored or\\infeasible\\$P-F$}',r'\shortstack{Feasible\\rejected\\$F-A$}',r'\shortstack{$A/F$\\(\%)}'],rows,long=True,
        note='All27 groups: eight separately executed shared-repair methods per family and ordinary repair only for DRL. P counts every budget attempt; F is the number of scored feasible proposals(moves length); A is accepted among F. P-F combines structural skips and infeasible proposals and is not decomposed into causes. F-A counts feasible proposals rejected. Shared budgets are400/800/500; ordinary DRL budgets300/700/500 for Solomon/Homberger/CVRPLIB. Means and sample SD describe five-seed case means, then all56/60/50 cases. P is fixed, with zero SD. Accepted/feasible rates retain undefined F=0 and their defined counts in the supporting rate table. CERA same-record native/shared repair is counted once; AM/DRL shared executions are retained separately despite controlled duplicate outcomes.',simulation=simulation)
    output['S_repair_rates27.tex']=P.tabular('Descriptive proposal ratios with their defined denominators.','tab:supp_repair_rates',
        ['Family','Method','Repair',r'$F/P$ (\%)',r'$A/P$ (\%)',r'$A/F$ (\%)',r'\shortstack{Defined $A/F$\\cases / records}'],rate_rows,long=True,
        note='Original within-record ratios are averaged over defined seeds within each five-seed case and then equally over defined cases, with sample case SD. One defined case retains its mean with SD n/a; zero defined cases remain a dash. A/F is not reconstructed as a ratio of family mean counts. Null F=0 rates remain unmeasured rather than zero. Percentages convert once; no new test or confidence interval is computed.',simulation=simulation)
    output['S_repair_outcomes27.tex']=P.tabular('Best-output costs and actual repair diagnostic observations.','tab:supp_repair_outcomes',
        ['Family','Method','Repair',r'\shortstack{Raw before\\cost}',r'\shortstack{Best output\\cost}',r'\shortstack{Before minus\\best}'],outcome_rows,long=True,
        note='Before cost is record.before.cost; best cost is diag.best_cost checked against the accepted pipeline. Reduction is their difference, not a sum of accepted proposal deltas. Simulated annealing may accept uphill moves and later return an earlier best output; accepted delta sums can be positive or negative and are not gain shares. Repair seconds are the original diagnostic timer, distinct from outer stage/pipeline timing. Mean and sample SD use complete five-seed case means. No costs, time or best-output change are attributed to move kinds.',simulation=simulation)
    output['S_repair_acceptance27.tex']=P.tabular('Actual repair timing and accepted-move diagnostics.','tab:supp_repair_acceptance',
        ['Family','Method','Repair','Repair (s)',r'\shortstack{Accepted move\\delta sum}',r'\shortstack{Accepted\\uphill moves}'],acceptance_rows,long=True,
        note='Original diagnostic seconds, signed sum of accepted move deltas and accepted uphill counts retain their own five-seed case means and sample SD. Uphill annealing acceptance is allowed; delta sums are not the final best-output improvement or gain shares. CERA same-record native/shared invocation is counted once. These outer groups preserve separate AM/DRL shared executions.',simulation=simulation)
    rows=[]
    for key,row in sorted(kinds.items()):
        repair,family,method,kind=key
        rows.append([*repair_labels(P,family,method,repair),P.tex(kind),str(int(P.number(row['proposed_mean']))),
            *[nullable_mean_sd(P,row,n,1.,1) for n in ('feasible','accepted','unscored_or_infeasible','feasible_rejections')]])
    output['S_repair_kinds108.tex']=P.tabular('Attempt and feasible/accepted counts for all four move kinds.','tab:supp_repair_kinds',
        ['Family','Method','Repair','Kind','$P$','$F$','$A$','$P-F$','$F-A$'],rows,long=True,
        note='All108 groups preserve relocate/swap/reinsert/two_opt counts. Original fixed cycling assigns exactly one quarter of P to each kind. Feasible moves and accepted decisions retain their original per-kind accounting, with five-seed case means and sample case SD. There is no per-kind allocation of best-output gain, before/best cost, repair time or contribution percentage.',simulation=simulation)
    if fresh is not None:
        rows=[]
        for row in sorted(fresh,key=lambda r:(r['family'],r['id'])):
            pieces=row['id'].split('_');lines=[];line=''
            for piece in pieces:
                if len(line)+len(piece)>27 and line:lines.append(line+'_');line=piece
                else:line=(line+'_' if line else '')+piece
            if line:lines.append(line)
            ident=r'\shortstack[l]{'+r'\\'.join(P.tex(x) for x in lines)+'}'
            rows.append([ident,*[str(row[name]) for name in ('customers','stations','obstacle_vertices','all_graph_nodes','dense_ordered_pairs')],P.fmt(row['observed_process_RSS_MiB'],nullable=True)])
        output['S_fresh166_dense_geometry.tex']=P.tabular('Independent fresh geometry and constructor RSS observations for all166 corrected test instances.','tab:supp_fresh_geometry',
            ['Case','$C$','$S$','$H$','$N=S+C+H$','$N^2$',r'\shortstack{Observed process\\RSS (MiB)}'],rows,long=True,
            note='N includes stations, customers and every polygon vertex. N^2 is the dense ordered-pair count, not a sparse adjacency claim or byte-size estimate. These independent fresh166 constructor observations do not establish800/1000 stress graph N. Sampled whole-process RSS includes runtime and retained allocator memory and is not graph-object size, a process-tree peak or a hard bound. Constructor wall time and graph.preprocess_seconds remain separate fields in the complete metadata projection.',simulation=simulation)
    return dict(tables=output,validation_points=validation,memory_groups=memory,fresh_geometry=fresh,
        repair_overall_projection=list(repairs.values()),repair_kind_projection=list(kinds.values()),
        source_counts=dict(validation22500=22500,validation_display_points=45,stress_groups=16,repair_groups=27,repair_kind_groups=108),
        new_statistical_inference=False,actual_source_acceptance_checked=False)


if __name__=='__main__':
    print(json.dumps(dict(prepared_pure_presentation=True,production_CLI=False,actual_result_files_read=0,new_inference=False,
        manuscript_modified=False,required='Already accepted Fig6 raw22500+lineage, original16stress groups, raw/repair27+108 typed descriptive exports; optional accepted fresh166 metadata.')))
