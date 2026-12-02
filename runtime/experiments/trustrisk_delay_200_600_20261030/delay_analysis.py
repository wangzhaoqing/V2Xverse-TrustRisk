"""Paired frozen-layout delay curves; missing/pending endpoints stay explicit."""
import random,statistics
from pathlib import Path
from artifact_io import read,rows,write
FAMILIES=['GHO','ULT','IVI','CUT','RTV']
def quantile(v,p):
    v=sorted(v);x=(len(v)-1)*p;i=int(x);u=x-i;return v[i]*(1-u)+v[min(i+1,len(v)-1)]*u
def metric(v,name):
    if v is None:return None
    if name=='collision':return float(v['endpoint']['collision'])
    if name=='safe_event_completion':return float(v['completion']['safe_event_completed'])
    return float(v['completion']['total_stopped_s'])
def analyse(jobs,state,references,out,runfolder=None,replicates=2000,seed=20261020):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);by={};families={}
    for r in references.values():
        j=r['job'];d=0 if j['condition']=='C0' else 400;by[j['candidate_id'],j['method'],d]=r;families[j['candidate_id']]=j['family']
    for j in jobs:by[j['candidate_id'],j['method'],int(round(j['configured_delay_s']*1000))]=state['records'].get(j['job_id'])
    table=[]
    for f in ['ALL']+FAMILIES:
        ids=sorted(cid for cid in families if f=='ALL' or families[cid]==f)
        for d in [0,200,400,600]:
            for m in ['M1','M2']:
                values=[by[cid,m,d] for cid in ids];valid=[v for v in values if v is not None];n=len(values);missing=n-len(valid)
                collision=sum(v['endpoint']['collision'] for v in valid);safe=sum(v['completion']['safe_event_completed'] for v in valid)
                table.append(dict(family=f,delay_ms=d,method=m,planned=n,valid=len(valid),missing_or_pending=missing,
                    collision=collision,safe_event_completion=safe,blocked=sum(v['endpoint']['blocked'] for v in valid),route_completed=sum(v['endpoint']['route_completed'] for v in valid),
                    collision_fraction_bounds=[collision/n,(collision+missing)/n],safe_completion_fraction_bounds=[safe/n,(safe+missing)/n],
                    mean_total_stopped_s=statistics.mean(v['completion']['total_stopped_s'] for v in valid) if valid else None,
                    source='REUSED_FROZEN_MAIN' if d in [0,400] else 'NEW_DELAY_EXTENSION'))
    grouped={f:sorted(cid for cid in families if families[cid]==f) for f in FAMILIES};rng=random.Random(seed)
    draws=[{f:[rng.choice(grouped[f]) for _ in grouped[f]] for f in FAMILIES} for _ in range(replicates)]
    paired=[]
    for d in [0,200,400,600]:
        for name in ['collision','safe_event_completion']:
            bounds={}
            for cid in families:
                a=metric(by[cid,'M2',d],name);b=metric(by[cid,'M1',d],name)
                al,ah=(0.,1.) if a is None else (a,a);bl,bh=(0.,1.) if b is None else (b,b);bounds[cid]=(al-bh,ah-bl)
            def avg(draw,k):return statistics.mean(statistics.mean(bounds[cid][k] for cid in draw[f]) for f in FAMILIES)
            boots=[(avg(v,0),avg(v,1)) for v in draws]
            paired.append(dict(delay_ms=d,metric=name,direction='M2_MINUS_M1',family_macro_difference_bounds=[avg(grouped,k) for k in [0,1]],
                paired_physical_bootstrap_envelope95=[quantile([v[0] for v in boots],.025),quantile([v[1] for v in boots],.975)],
                missing_values=sum(by[cid,m,d] is None for cid in families for m in ['M1','M2']),replicates=replicates,seed=seed))
    macro=[]
    for d in [0,200,400,600]:
        for m in ['M1','M2']:
            group=[r for r in table if r['family'] in FAMILIES and r['delay_ms']==d and r['method']==m]
            macro.append(dict(delay_ms=d,method=m,families_equal_weight=5,
                collision_fraction_bounds=[statistics.mean(r['collision_fraction_bounds'][k] for r in group) for k in [0,1]],
                safe_completion_fraction_bounds=[statistics.mean(r['safe_completion_fraction_bounds'][k] for r in group) for k in [0,1]]))
    timing=[]
    if runfolder:
        for j in jobs:
            if j['job_id'] not in state['records']:continue
            p=Path(runfolder)/j['job_id']/(j['method']+'_'+j['condition']+'_timing.jsonl')
            delivered=[r for r in rows(p) if r['state']=='DELIVERED'];aoi=[s['aoi_s'] for r in delivered for s in r['sensors']]
            timing.append(dict(job_id=j['job_id'],configured_delay_s=j['configured_delay_s'],delivered=len(delivered),
                queue_age_min_s=min(r['queue_age'] for r in delivered),queue_age_max_s=max(r['queue_age'] for r in delivered),
                source_aoi_min_s=min(aoi),source_aoi_max_s=max(aoi),scope='Frame-derived source time, application queue; not measured network latency'))
    write(out/'FAMILY_DELAY_TABLES.json',table);write(out/'FIVE_FAMILY_MACRO.json',macro);write(out/'PAIRED_PHYSICAL_BOOTSTRAP.json',paired);write(out/'REALIZED_INPUT_TIMING.json',timing)
    write(out/'ANALYSIS_SCOPE.json',dict(valid_new=len(state['records']),unresolved_new=len(state['unresolved']),pending_new=len(jobs)-len(state['attempts']),
        scope='Conditional frozen-layout paired evidence; old0/400ms reused across batches. Missing/pending binary values bounded, never filled into raw records. Total stopping includes failures and is not needless stopping. Zero observed paired difference is not equivalence or population-zero-risk proof.',
        new_delay_reference_feasibility='Not independently calibrated for200/600ms; testing failure/degradation is the purpose. Do not transfer C0/C1 feasibility labels.',
        formal_main='Original399 valid +1 unresolved retained; these curves concern M1/M2 only.',
        other_robustness='No packet-loss or occlusion injection performed by this package.'))
    return table,paired
