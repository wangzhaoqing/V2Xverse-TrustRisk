"""Compare native endpoints only on identical fixtures with observed checkpoint loads."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from audit_clearance_candidate import audit as audit_levels

IDENTITY = ('route_sha256','scenario_sha256','parameters_sha256','navigation_sha256',
            'rsu','condition','seed','agent_config_sha256','loaded_checkpoints','fixture_behavior')
ARMS = ('M2','P26','candidate')
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'results/scenario_diversity_20261128/fixture_regression_v3'
INCOMPLETE = (OSError,ValueError,KeyError,TypeError)


def load(path):
    return json.loads(path.read_text())


def identity(folder):
    try:
        row=load(folder/'pair_identity.json')
        fields={k:row.get(k) for k in IDENTITY}
        fields['agent_config_sha256']=row.get('adapter_hashes',{}).get('agent.yaml')
    except INCOMPLETE:
        fields={k:None for k in IDENTITY}
    try:
        options=load(folder/'runtime_options.json')
        adapters=options['scenario_adapter_sha256']
        fields['fixture_behavior']=dict(
            complete_interaction=options['complete_interaction'],lead_stop_gate=options['lead_stop_gate'],
            cutin_lane_control=options['cutin_lane_control'],
            scenario_files={name:adapters[name] for name in ('native_entry.py','route_trigger_fix.py',
                'occluder_layout.py','interaction_observer.py')},
            cutin_adapter=options['cutin_adapter_sha256'] if options['cutin_lane_control'] else None,
            lead_stop_adapter=options['lead_stop_adapter_sha256'] if options['lead_stop_gate'] else None)
    except INCOMPLETE:
        fields['fixture_behavior']=None
    try:
        with (folder/'M2_C0_model_loads.jsonl').open() as stream:
            loads=[json.loads(line) for line in stream]
        checkpoints=[(Path(r['path']).suffix,r['sha256']) for r in loads
                     if r.get('status')=='torch.load_returned' and r.get('sha256')]
        # The standard project loads the fusion model (.pth) and planner (.ckpt).
        if {ext for ext,_ in checkpoints} >= {'.pth','.ckpt'}:
            fields['loaded_checkpoints']=sorted(checkpoints)
    except INCOMPLETE:
        pass
    return fields


def arm(folder):
    if not (folder/'result.json').is_file():
        return dict(terminal=False,reason='pending')
    try:
        r=load(folder/'result.json')
        native=r.get('native_records') or []
        if (len(native)!=1 or not r.get('native_status')
                or r['native_status']=='NO_NATIVE_TERMINAL' or native[0].get('status')!=r['native_status']
                or type(r.get('collision_count')) is not int):
            return dict(terminal=False,reason='incomplete_native_terminal')
        metrics=dict(terminal=True,status=r['native_status'],safe=bool(r['safe_complete_interaction']),
                     collision_count=r['collision_count'],stopped_s=r['stopped_seconds'],
                     observed_s=r['observed_seconds'],route_pct=r['route_pct'])
    except INCOMPLETE as exc:
        return dict(terminal=False,reason='incomplete_result',detail=str(exc))
    metrics['identity']=identity(folder)
    try:
        levels=audit_levels(folder)
        metrics['levels']=levels
        metrics['level_persistence']=levels['enabled']
        if not levels['hud_control_mismatches']:
            metrics['direct_l2_to_l0']=levels['observed']['direct_l2_l0']
            metrics['risk_return_within_3_sim_seconds']=levels['observed']['reentry_l2_or_l3_within_3s']
    except INCOMPLETE as exc:
        metrics['levels']=dict(v2_compliance='incomplete_telemetry',detail=str(exc))
    return metrics


def differences(a,b):
    if not a['terminal'] or not b['terminal']:
        return ['native_terminal']
    return [k for k in IDENTITY if a['identity'].get(k) is None or b['identity'].get(k) is None
            or a['identity'][k]!=b['identity'][k]]


def totals(items,planned):
    stopped=[x['stopped_s'] for x in items if isinstance(x['stopped_s'],(int,float))]
    audited=[x for x in items if 'direct_l2_to_l0' in x]
    return dict(terminal=len(items),planned=planned,safe=sum(x['safe'] for x in items),
                collisions=sum(x['collision_count'] for x in items),
                zero=sum(x['collision_count']==0 for x in items),
                median_stopped_s=statistics.median(stopped) if stopped else None,
                audited_levels=len(audited),direct_l2_to_l0=sum(x['direct_l2_to_l0'] for x in audited),
                risk_return_within_3_sim_seconds=sum(x['risk_return_within_3_sim_seconds'] for x in audited))


def paired_effects(matched, reference):
    """Candidate minus reference. Failure-shortened trips remain identifiable."""
    count=len(matched)
    gains=[r['case'] for r in matched if r['candidate']['safe'] and not r[reference]['safe']]
    losses=[r['case'] for r in matched if r[reference]['safe'] and not r['candidate']['safe']]
    both_safe=[r for r in matched if r['candidate']['safe'] and r[reference]['safe']]
    stops=[r['candidate']['stopped_s']-r[reference]['stopped_s'] for r in both_safe
           if all(isinstance(r[k]['stopped_s'],(int,float)) for k in ('candidate',reference))]
    zero_delta=sum((r['candidate']['collision_count']==0)-(r[reference]['collision_count']==0)
                   for r in matched)
    return dict(matched_conditions=count,safe_gains=gains,safe_losses=losses,
                safe_complete_difference_pp=100*(len(gains)-len(losses))/count if count else None,
                zero_collision_difference_pp=100*zero_delta/count if count else None,
                jointly_safe_conditions=len(both_safe),jointly_safe_observed_stop_pairs=len(stops),
                median_paired_stop_difference_s_among_jointly_safe=statistics.median(stops) if stops else None)


def comparison(campaign, baseline=BASE):
    rows=[]
    cases=[job['case'] for job in load(campaign/'plan.json')]
    if len(set(cases))!=len(cases):
        raise ValueError('Duplicate native condition in plan')
    for case in cases:
        row=dict(case=case)
        for name in ARMS:
            folder=(campaign if name=='candidate' else baseline)/case
            row[name]=arm(folder/('P26' if name=='candidate' else name)/'attempt_1')
        row['identity_mismatches']=differences(row['P26'],row['candidate'])
        row['M2_P26_identity_mismatches']=differences(row['M2'],row['P26'])
        rows.append(row)
    matched=[r for r in rows if not r['identity_mismatches'] and not r['M2_P26_identity_mismatches']]
    return dict(rows=rows,planned=len(cases),
                totals={k:totals([r[k] for r in rows if r[k]['terminal']],len(rows)) for k in ARMS},
                candidate_minus_P26=paired_effects(matched,'P26'),
                candidate_minus_M2=paired_effects(matched,'M2'),
                matched_cases=[r['case'] for r in matched],
                matched_totals={k:totals([r[k] for r in matched],len(rows)) for k in ARMS},
                paired_safe_gains=[r['case'] for r in matched if r['candidate']['safe'] and not r['P26']['safe']],
                paired_safe_losses=[r['case'] for r in matched if r['P26']['safe'] and not r['candidate']['safe']],
                paired_new_collisions=[r['case'] for r in matched
                                       if r['candidate']['collision_count']>r['P26']['collision_count']],
                candidate_v2_compliance_counts=dict(Counter(r['candidate']['levels']['v2_compliance']
                                                            for r in matched)),
                scope='totals are observed endpoints; matched_totals use only the same three-arm fixtures and checkpoint hashes. Planned denominator includes unfinished and failed trials. A quick risk return may follow a valid three-second clearance and does not itself indicate a premature release.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    args=parser.parse_args()
    report=comparison(args.campaign)
    target=args.campaign/'comparison.json'
    draft=target.with_suffix('.tmp')
    draft.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    draft.replace(target)
    print(report['matched_cases'],report['matched_totals'],report['candidate_v2_compliance_counts'])
