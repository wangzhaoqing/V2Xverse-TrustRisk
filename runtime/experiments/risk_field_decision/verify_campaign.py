"""Final evidence audit; unsuccessful policy trials remain in the inventory."""
import argparse
from pathlib import Path

from campaign import FREEZE, aggregate, save
from compare import read, rows, digest, summarize


def verify_cell(folder, policy):
    summary=summarize(folder)
    identity=read(folder/'development_identity.json')['sha256']
    case=summary['case'];condition=summary['condition']
    expected_models=sorted({h for _,h in read(FREEZE/'runtime/SOURCE_MODEL_REFERENCE.json')['models']})
    end=read(folder/('M2_'+condition+'_scene_end.json'))
    callbacks=end['collision_events']
    # A target-only collision is an invalid scene, not a driving collision.
    ego_events=[r for r in callbacks if r['role']=='ego' or r['other_id']==end['ego_id']]
    checks=dict(summary['checks'])
    measured=folder/'campaign_cell.json'
    if measured.exists():
        # Includes recovery endpoints, shadow confirmation and optional
        # anticipatory-planning gates, not only the shared native audit.
        checks.update({'measured_'+k:v for k,v in read(measured)['checks'].items()})
    if (folder/'single_source.py').exists():
        audit=rows(folder/'single_source_audit.jsonl')
        checks['single_head_exact']=bool(audit) and all(all(r['equal'].values()) for r in audit)
    checks.update(snapshot_identity=all(identity.get(k)==h and digest(folder/k)==h for k,h in policy.items()),
        frozen_case=summary['site_sha256']==digest(FREEZE/'cases'/(case+'.json')),
        frozen_route=summary['route_sha256']==digest(FREEZE/'runtime/PUBLISHED_ROUTES'/(case+'.json')),
        expected_models=summary['model_hashes']==expected_models,
        collision_sources_agree=bool(ego_events)==bool(sum(summary['collisions'].values())),
        no_cleanup_errors=not end['cleanup_errors'])
    return dict(folder=str(folder),case=case,condition=condition,checks=checks,
                passed=all(checks.values()),native_status=summary['native_status'],
                callback_events=len(callbacks),native_collision_events=sum(summary['collisions'].values()))


def verify(root,candidate):
    aggregate(root);records=read(root/'summary.json')['records'];cells=[];preflight=[];errors=[]
    for record in records:
        folder=Path(record['folder'])
        if not (folder/'evaluator_process.json').exists():
            preflight.append(dict(revision=record['revision'],case=record['case'],condition=record['condition'],folder=str(folder)))
            continue
        try:cells.append(verify_cell(folder,read(root/'policies'/record['revision']/'identity.json')))
        except Exception as exc:errors.append(dict(folder=str(folder),error=repr(exc)))
    previous=root/'previous_regression.json';prior={}
    if previous.exists():
        prior=read(previous)
        for name in prior['cells']:
            folder=Path(prior['root'])/name
            try:cells.append(verify_cell(folder,read(root/'policies'/candidate/'identity.json')))
            except Exception as exc:errors.append(dict(folder=str(folder),error=repr(exc)))
    stages={split:(read(root/('p1_vs_'+candidate+'_'+split+'.json'))['passed']
              if (root/('p1_vs_'+candidate+'_'+split+'.json')).exists() else False)
            for split in ('development','validation')}
    stages['previous_regression']=len(prior.get('cells',{}))==4 and all(r['passed'] for r in prior.get('cells',{}).values())
    h=root/'historical_m0.json'
    stages['historical_m0_complete']=h.exists() and read(h)['paired']==8 and not read(h)['missing']
    h=root/'historical_p1_regression.json'
    stages['historical_p1_complete']=h.exists() and read(h)['paired']==4 and not read(h)['missing']
    integrity=bool(cells) and not errors and all(r['passed'] for r in cells)
    report=dict(candidate=candidate,physical_attempts=len(cells)+len(errors),preflight_attempts=len(preflight),
        total_fresh_attempts=len(cells)+len(errors)+len(preflight),integrity_passed=integrity,stages=stages,
        acceptance_passed=integrity and all(stages.values()),cells=cells,preflight=preflight,errors=errors,
        interpretation='Integrity accepts faithfully recorded blocked trials; stage acceptance is relative to P1 and is not universal route success.')
    save(root/'final_audit.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--candidate',default='p4');p.add_argument('--require-pass',action='store_true')
    a=p.parse_args();r=verify(a.out.resolve(),a.candidate)
    print({k:v for k,v in r.items() if k not in ('cells','preflight')})
    if a.require_pass and not r['acceptance_passed']:raise SystemExit(1)
