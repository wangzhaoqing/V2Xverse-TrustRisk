"""Secondary old-case comparison against the previously accepted P1, all four cells.

Descriptive, not an additional tuning set or a new same-batch paired experiment.
"""
import argparse
from pathlib import Path

from campaign import ROOT, save
from check_optimization import encounter
from compare import read, summarize


def compare(root, regression, candidate):
    pairs=[];missing=[]
    p1_identity=read(root/'policies/p1/identity.json')
    candidate_identity=read(root/'policies'/candidate/'identity.json')
    for case in ('GHO_Q03','GHO_Q05'):
        for condition in ('C0','C1'):
            name=case+'_'+condition
            a=ROOT/'results/decision_opt_pilot1'/name;b=regression/name
            if not (b/'acceptance.json').exists():missing.append(name);continue
            sa,sb=summarize(a),summarize(b)
            checks=dict(matched_inputs=all(sa[k]==sb[k] for k in ('case','condition','site_sha256','route_sha256','model_hashes')),
                        old_p1_accepted=read(a/'acceptance.json')['passed'],
                        evidence=all(sa['checks'].values()) and all(sb['checks'].values()))
            for folder,identity,key in ((a,p1_identity,'p1_identity'),(b,candidate_identity,'candidate_identity')):
                staged=read(folder/'development_identity.json')['sha256']
                checks[key]=all(staged.get(n)==h for n,h in identity.items())
            if not all(checks.values()):raise ValueError('Historical P1 identity/evidence mismatch: '+name)
            ea,eb=encounter(a,condition),encounter(b,condition)
            pairs.append(dict(case=case,condition=condition,checks=checks,p1_folder=str(a),candidate_folder=str(b),
                p1_game_s=sa['game_s'],candidate_game_s=sb['game_s'],saved_game_s=sa['game_s']-sb['game_s'],
                p1_stop_s=sa['stationary_after_staging_s'],candidate_stop_s=sb['stationary_after_staging_s'],
                p1_min_gap_m=ea['min_active_body_gap_m'],candidate_min_gap_m=eb['min_active_body_gap_m'],
                candidate_native_complete=sb['native_status']=='Completed' and sb['route_pct']==100,
                candidate_regression_passed=read(b/'acceptance.json')['passed'],
                within_main_time_tolerance=sb['game_s']<=sa['game_s']+max(2.,.1*sa['game_s'])))
    report=dict(candidate=candidate,scope='All four earlier accepted P1 cells; historical supplementary comparison, not the new development/validation cohort.',
                paired=len(pairs),missing=missing,p1_total_game_s=sum(p['p1_game_s'] for p in pairs),
                candidate_total_game_s=sum(p['candidate_game_s'] for p in pairs),pairs=pairs)
    save(root/'historical_p1_regression.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--regression',type=Path,required=True);p.add_argument('--candidate',default='p4')
    a=p.parse_args();r=compare(a.out.resolve(),a.regression.resolve(),a.candidate)
    print({k:v for k,v in r.items() if k!='pairs'})
