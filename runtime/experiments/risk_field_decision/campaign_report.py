"""Paired engineering gates, retaining every planned cell and failed attempt."""
import argparse
import json
from pathlib import Path
import sys

from campaign import DEVELOPMENT, VALIDATION, aggregate, save
from compare import read


def assess(a,b):
    """A failure cannot become an efficiency win by terminating early."""
    identity = all(a.get(k)==b.get(k) and a.get(k) is not None for k in
                   ('case','condition','site_sha256','route_sha256','model_hashes'))
    common = a['safe_complete'] and b['safe_complete']
    ga,gb=a.get('min_active_body_gap_m'),b.get('min_active_body_gap_m')
    checks = dict(matched_inputs=identity,evidence=a['evidence_ok'] and b['evidence_ok'],
        candidate_collision_free=b.get('collision_events')==0 and b.get('overlap_frames')==0,
        candidate_safety_infractions_zero=bool(b.get('infractions')) and all(v==0
            for k,v in b['infractions'].items() if k not in ('vehicle_blocked','route_timeout')),
        no_new_collision=b.get('collision_events') is not None and a.get('collision_events') is not None
                         and b['collision_events']<=a['collision_events'],
        no_lost_completion=not a['completed'] or b['completed'],
        no_added_overlap=b.get('overlap_frames',10**9)<=a.get('overlap_frames',0),
        no_added_infraction=all(v<=a.get('infractions',{}).get(k,0) for k,v in b.get('infractions',{}).items()),
        no_new_close_pass=not (ga is not None and gb is not None and ga>=.5 and gb<.5),
        no_large_time_regression=not common or b['game_s']<=a['game_s']+max(2.,.1*a['game_s']))
    if 'recovery_task' in a or 'recovery_task' in b:
        ta,tb=a.get('recovery_task',{}),b.get('recovery_task',{})
        checks.update(recovery_evidence=bool(ta) and bool(tb),
            no_lost_recovery_task=not a.get('prescribed_task_complete') or bool(b.get('prescribed_task_complete')),
            no_new_dangerous_release=not tb.get('dangerous_release_observed') or bool(ta.get('dangerous_release_observed')),
            no_lost_recovery_corridor=not ta.get('corridor_verified') or bool(tb.get('corridor_verified')))
    return dict(case=a['case'],condition=a['condition'],checks=checks,passed=all(checks.values()),
                common_safe_complete=common,saved_game_s=a['game_s']-b['game_s'] if common else None,
                baseline=a,candidate=b)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    p.add_argument('--baseline',default='p1');p.add_argument('--candidate',default='p4')
    p.add_argument('--split',choices=['development','validation'],default='development')
    p.add_argument('--cases',nargs='+');p.add_argument('--require-pass',action='store_true')
    a=p.parse_args();cases=a.cases or (DEVELOPMENT if a.split=='development' else VALIDATION)
    pairs=[];missing=[]
    for case in cases:
        for condition in ('C0','C1'):
            files=[a.out/v/(case+'_'+condition)/'campaign_cell.json' for v in (a.baseline,a.candidate)]
            if not all(f.exists() for f in files):missing.append(case+'_'+condition);continue
            pairs.append(assess(*[read(f) for f in files]))
    common=[p for p in pairs if p['common_safe_complete']]
    sums={k:sum(p[k]['game_s'] for p in common) for k in ('baseline','candidate')}
    repaired=sum(not p['baseline']['safe_complete'] and p['candidate']['safe_complete'] for p in pairs)
    improved=repaired>0 or sums['baseline']-sums['candidate']>.2
    result=dict(split=a.split,baseline=a.baseline,candidate=a.candidate,planned=len(cases)*2,
                paired=len(pairs),missing=missing,checks_passed=sum(p['passed'] for p in pairs),
                baseline_safe_completed=sum(p['baseline']['safe_complete'] for p in pairs),
                candidate_safe_completed=sum(p['candidate']['safe_complete'] for p in pairs),
                common_success_pairs=len(common),common_success_total_game_s=sums,
                saved_game_s=sums['baseline']-sums['candidate'],repaired_failures=repaired,
                time_wins=sum(p['saved_game_s']>.2 for p in common),
                time_losses=sum(p['saved_game_s']<-.2 for p in common),
                time_ties=sum(abs(p['saved_game_s'])<=.2 for p in common),development_improved=improved,pairs=pairs,
                passed=not missing and bool(pairs) and all(p['passed'] for p in pairs)
                    and (a.split!='development' or improved))
    save(a.out/(a.baseline+'_vs_'+a.candidate+'_'+a.split+'.json'),result)
    aggregate(a.out)
    print(json.dumps({k:v for k,v in result.items() if k!='pairs'},indent=2))
    if a.require_pass and not result['passed']:sys.exit(1)


if __name__=='__main__':main()
