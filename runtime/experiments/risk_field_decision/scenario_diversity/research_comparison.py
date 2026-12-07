"""Compare native endpoints only on identical fixtures with observed checkpoint loads."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics

from audit_clearance_candidate import audit as audit_levels
from research_flow_metrics import from_trial as observed_flow

IDENTITY = ('route_sha256','scenario_sha256','parameters_sha256','navigation_sha256',
            'rsu','condition','seed','agent_config_sha256','loaded_checkpoints','fixture_behavior')
ARMS = ('M2','P26','candidate')
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'results/scenario_diversity_20261128/fixture_regression_v3'
INCOMPLETE = (OSError,ValueError,KeyError,TypeError,AttributeError)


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
            activation=options.get('fixture_activation'),
            activation_actual=load(folder/'fixture_revision_identity.json') if options.get('fixture_activation') else None,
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
        if (not isinstance(native,list) or len(native)!=1 or not isinstance(native[0],dict) or not r.get('native_status')
                or r['native_status']=='NO_NATIVE_TERMINAL' or native[0].get('status')!=r['native_status']
                or type(r.get('collision_count')) is not int):
            return dict(terminal=False,reason='incomplete_native_terminal')
        metrics=dict(terminal=True,status=r['native_status'],safe=r.get('safe_complete_interaction') is True,
                     collision_count=r['collision_count'],stopped_s=r.get('stopped_seconds'),
                     observed_s=r.get('observed_seconds'),route_pct=r.get('route_pct'))
    except INCOMPLETE as exc:
        return dict(terminal=False,reason='incomplete_result',detail=str(exc))
    metrics['native_wall_s']=r.get('wall_seconds')
    closure=r.get('interaction_closure') or {}
    if not isinstance(closure,dict):closure={}
    events=closure.get('interactions') or []
    metrics['interaction_triggered']=bool(events) and all(isinstance(x,dict) and x.get('trigger_seen') for x in events)
    metrics['interaction_completed']=bool(closure.get('all_interactions_completed'))
    metrics['post_completion_seconds']=closure.get('post_completion_seconds')
    frame_levels = r.get('levels') or {}
    if not isinstance(frame_levels,dict):frame_levels={}
    counts={k:v for k,v in frame_levels.items() if type(v) in (int,float) and math.isfinite(v) and v>=0.}
    if sum(counts.values()) and isinstance(metrics['observed_s'],(int,float)) and math.isfinite(metrics['observed_s']):
        metrics['l3_seconds'] = metrics['observed_s']*counts.get('3',0)/sum(counts.values())
    metrics['identity']=identity(folder)
    try:
        metrics['flow']=observed_flow(folder)
    except INCOMPLETE as exc:
        metrics['flow']=dict(status='missing_matched_motion',detail=str(exc))
    try:
        levels=audit_levels(folder)
        metrics['levels']=levels
        metrics['level_persistence']=levels['enabled']
        metrics['l3_entries']=levels['l3_entries']
        if levels.get('decisions',0)>0 and not levels['hud_control_mismatches']:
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
                pending=planned-len(items),
                collision_conditions=sum(x['collision_count']>0 for x in items),
                collision_events=sum(x['collision_count'] for x in items),
                # Historical `collisions` is an EVENT count, not a condition count.
                collisions=sum(x['collision_count'] for x in items),
                zero=sum(x['collision_count']==0 for x in items),
                triggered=sum(bool(x.get('interaction_triggered')) for x in items),
                interaction_completed=sum(bool(x.get('interaction_completed')) for x in items),
                zero_but_interaction_incomplete=sum(x['collision_count']==0 and not x.get('interaction_completed') for x in items),
                median_stopped_s=statistics.median(stopped) if stopped else None,
                l3_entries=sum(x['l3_entries'] for x in audited),
                l3_seconds=sum(x.get('l3_seconds',0.) for x in audited),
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
    both_triggered=[r for r in matched if r['candidate'].get('interaction_triggered') and r[reference].get('interaction_triggered')]
    triggered_zero_delta=sum((r['candidate']['collision_count']==0)-(r[reference]['collision_count']==0)
                            for r in both_triggered)
    flow_changes={}
    for key in ('l0_full_brake_entries','full_brake_entries','stop_episodes_at_least_500ms',
                'longest_stop_episode_s','mean_speed_mps'):
        values=[r['candidate']['flow'][key]-r[reference]['flow'][key] for r in both_safe
                if all(isinstance(r[k].get('flow',{}).get(key),(int,float)) for k in ('candidate',reference))]
        flow_changes[key]=dict(pairs=len(values),median_candidate_minus_reference=statistics.median(values) if values else None)
    for key in ('acceleration_mps2','jerk_mps3','lateral_acceleration_mps2'):
        values=[r['candidate']['flow'][key]['rms']-r[reference]['flow'][key]['rms'] for r in both_safe
                if all(isinstance(r[k].get('flow',{}).get(key,{}).get('rms'),(int,float)) for k in ('candidate',reference))]
        flow_changes[key+'_rms']=dict(pairs=len(values),median_candidate_minus_reference=statistics.median(values) if values else None)
    return dict(matched_conditions=count,safe_gains=gains,safe_losses=losses,
                safe_complete_difference_pp=100*(len(gains)-len(losses))/count if count else None,
                zero_collision_difference_pp=100*zero_delta/count if count else None,
                both_triggered_conditions=len(both_triggered),
                zero_collision_difference_pp_among_both_triggered=100*triggered_zero_delta/len(both_triggered) if both_triggered else None,
                jointly_safe_conditions=len(both_safe),jointly_safe_observed_stop_pairs=len(stops),
                median_paired_stop_difference_s_among_jointly_safe=statistics.median(stops) if stops else None,
                flow_changes_among_jointly_safe=flow_changes)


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
    draft=target.with_suffix('.{}.tmp'.format(os.getpid()))
    draft.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    draft.replace(target)
    print(report['matched_cases'],report['matched_totals'],report['candidate_v2_compliance_counts'])
