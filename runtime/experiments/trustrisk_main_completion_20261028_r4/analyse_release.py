"""Registered counts and paired instance bootstrap, with explicit coverage."""
import collections,json,random
from pathlib import Path
from suite_io import read,write

def analyse(out):
    out=Path(out);result=dict(version='V2_REGISTERED_ANALYSIS_V1',formal={},method_success_claims_prespecified=False)
    for scope in ['main','recovery']:
        path=out/('formal_'+scope)/'summary.json'
        if not path.exists():result['formal'][scope]=dict(completed=0,status='NOT_RUN');continue
        source=read(path);groups=collections.defaultdict(list)
        for r in source['results']:
            j=r['job'];key=(j.get('family',j.get('state')),j['condition'],j['method']);groups[key].append(r)
        table=[]
        for key,rr in sorted(groups.items()):
            row=dict(group=key[0],condition=key[1],method=key[2],valid_completed_runs=len(rr),
                collision_runs=sum(r['endpoint']['collision'] is True for r in rr),
                prescribed_completed_runs=sum(bool(r['completion'].get('safe_event_completed',r['completion'].get('prescribed_task_completed'))) for r in rr),
                blocked_runs=sum(r['endpoint']['blocked'] for r in rr),timeout_runs=sum(r['endpoint']['timed_out'] for r in rr))
            row['total_stopped_s']=[r['completion'].get('total_stopped_s') for r in rr]
            row['all_run_duration_s']=[r['completion'].get('event_duration_s') for r in rr]
            row['conditional_success_duration_s']=[r['completion'].get('event_duration_s') for r in rr if r['completion'].get('safe_event_completed',r['completion'].get('prescribed_task_completed'))]
            if scope=='recovery':
                row.update(recovery_delays_s=[r['recovery']['recovery_delay_s'] for r in rr if r['recovery']['recovery_delay_s'] is not None],
                    recovery_right_censored_runs=sum(r['recovery']['recovery_right_censored'] for r in rr),
                    no_clear_runs=sum(r['recovery']['clear_time'] is None for r in rr),
                    rsu_loss_exposed_runs=sum(r['recovery']['input_loss_exposed'] for r in rr),
                    cv_proxy_dangerous_release_runs=sum(r['completion']['dangerous_release_observed'] for r in rr))
            table.append(row)
        result['formal'][scope]=dict(planned=source['planned'],completed=source['completed'],infrastructure_error=source['error'],groups=table,
            incomplete_attempts_retained=True,missing_native_collision_imputed=False)
        if scope=='main':
            strata=collections.defaultdict(list);heldout=[]
            for r in source['results']:
                j=r['job'];strata[(j['family'],j['condition'],j['risk_label'],j['method'])].append(r)
                if j.get('held_out_layout'):heldout.append(dict(job=j,endpoint=r['endpoint'],completion=r['completion']))
            result['formal'][scope]['risk_strata']=[dict(family=k[0],condition=k[1],risk=k[2],method=k[3],runs=len(rr),collisions=sum(r['endpoint']['collision'] for r in rr),safe_completions=sum(r['completion']['safe_event_completed'] for r in rr)) for k,rr in sorted(strata.items())]
            result['formal'][scope]['reserved_layout_records']=heldout
            by=collections.defaultdict(dict)
            for r in source['results']:by[(r['job']['family'],r['job']['candidate_id'])][(r['job']['method'],r['job']['condition'])]=r
            boot=[]
            for baseline in ['M0','M1']:
                for metric in ['collision','safe_completion']:
                    families=collections.defaultdict(list)
                    for (family,cid),rr in by.items():
                        if not all((m,c) in rr for m in ['M2',baseline] for c in ['C0','C1']):continue
                        def score(r):return float(r['endpoint']['collision']) if metric=='collision' else float(r['completion']['safe_event_completed'])
                        families[family].append(sum(score(rr['M2',c])-score(rr[baseline,c]) for c in ['C0','C1'])/2)
                    if len(families)!=5:
                        boot.append(dict(comparison='M2-'+baseline,metric=metric,status='FIVE_FAMILY_PAIRED_COVERAGE_INCOMPLETE'));continue
                    point=sum(sum(v)/len(v) for v in families.values())/5;rng=random.Random(20261020);samples=[]
                    for _ in range(2000):samples.append(sum(sum(rng.choice(v) for i in v)/len(v) for v in families.values())/5)
                    samples.sort();boot.append(dict(comparison='M2-'+baseline,metric=metric,macro_difference=point,
                        percentile_interval95=[samples[49],samples[1949]],physical_instances=sum(map(len,families.values())),
                        paired_unit='physical instance with both C0/C1 retained',bootstrap_replicates=2000,seed=20261020))
            result['formal'][scope]['paired_analysis']=boot
    write(out/'REGISTERED_ANALYSIS.json',result);return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();analyse(a.out)
