"""Offline re-evaluation of the pinned R2A timeout. No simulator or policy calls."""
import re
from pathlib import Path
from suite_io import read,verify
from method_contract import audit_mode
from terminal_review import timed_out_terminal
from independent_evaluator import evaluate

def reassess(folder,here):
    folder,here=Path(folder),Path(here)
    def rows(s):
        import json
        return [json.loads(x) for x in (folder/('M1_C0_'+s+'.jsonl')).read_text(encoding='utf8').splitlines() if x.strip()]
    old=read(folder/'smoke_summary.json');r=old['results'][0];case=read(folder/'site.json')
    if (case['candidate_id'],r['method'],r['condition'])!=('R2A','M1','C0'):
        raise ValueError('Timeout recovery is limited to the reviewed R2A M1 C0 cell')
    if case!=read(here/'cases/R2A.json'):raise ValueError('Timeout case changed')
    verify(folder,read(folder/'staged_lock.json'))
    official=[]
    for p in sorted(folder.glob('evaluator_diagnostic_*.json')):
        official.extend(read(p).get('_checkpoint',{}).get('records',[]))
    log=(folder/'evaluator.log').read_text(encoding='utf8',errors='replace')
    timing=rows('timing');done=[x for x in timing if x['state']=='INFERENCE_COMPLETED']
    delivered=[x for x in timing if x['state'] in ['DELIVERED','DROPPED_RSU']]
    controls=rows('applied_control');native=rows('native_visibility');perception=rows('perception')
    m1=rows('m1');navigation=rows('navigation_control');receipts=[x for x in rows('common_input') if x.get('completed')]
    scene=rows('scene');active=[x for x in scene if not x['staging']];road=rows('road_occupancy')
    end=read(folder/'M1_C0_scene_end.json');cleanup=read(folder/'cleanup_verification.json')
    cfg=read(folder/'M1_CONFIG.json');models=rows('model_loads')
    expected_models=read(here/'SOURCE_MODEL_REFERENCE.json')['models']
    checks=dict(
        recognized_route_timeout=timed_out_terminal(official),
        normal_exit=old.get('error') is None and r.get('returncode')==0,
        no_unexpected_error=not any(re.match(r'^(?:[\w.]*Error|[\w.]*Exception):',line.strip())
                                    for line in log.splitlines()) and 'Valid results, skip!' not in log,
        mode=audit_mode(log,'M1')['mode_verified'],
        controls=len([x for x in controls if x['provider']=='METHOD'])==len(done)>0
                 and all(not x['scenario_risk_override'] for x in controls),
        timing=bool(delivered) and all(abs(x['configured_delay'])<1e-8 and x['queue_age']>=-1e-5 and x['sensors']
                and all(s['aoi_s']>=x['queue_age']-1e-5 for s in x['sensors']) for x in delivered),
        native=len(native)==2*len(done) and {x['source'] for x in native}=={'ego','rsu'},
        perception=len(perception)==len(done) and not any(x.get('nonfinite_paths') for x in perception),
        m1_config=cfg==read(here/'configs/T2.json') and len(m1)==len(done)
                  and all(x['config']==cfg for x in m1),
        navigation=len(navigation)==len(done)>0 and len({x['step'] for x in navigation})==len(done)
             and all(x['version']=='NAV_PP_V1' and x['longitudinal_unchanged'] for x in navigation),
        revision='[REC_CAND_V5] enabled' not in log,
        receipts=len(receipts)==len(done)>0 and len({x['step'] for x in receipts})==len(done)
             and {x['step'] for x in receipts}=={x['step'] for x in done}
             and all(x['ego_packets']==1 and x['actual_rsu_packets']==x['delivered_packets']==1
                     and not x['drop_active'] for x in receipts),
        models=sorted({(x['path'],x['sha256']) for x in models})==[tuple(x) for x in expected_models],
        cleanup=bool(end) and not end.get('cleanup_errors') and cleanup.get('after_commit')==[],
        no_controlled_terminal=end.get('terminal') is None and not (folder/'M1_C0_terminal.json').exists(),
        continuous_scene=bool(active) and all(b['frame']==a['frame']+1 and abs(b['t']-a['t']-.05)<.001
                                             for a,b in zip(active,active[1:])),
        road_coverage=len(road)==len(active) and {x['frame'] for x in road}=={x['frame'] for x in active},
    )
    if not all(checks.values()):raise ValueError('Timeout evidence rejected: '+str([k for k,v in checks.items() if not v]))
    ev=evaluate(case,scene,receipts,'EVALUATOR_TIMEOUT',end.get('collision_events',[]))
    ev.update(raw_road_query_anomaly_frames=[x['frame'] for x in road if not x['all_sampled_points_driving']],
              road_records=len(road),road_legal_pass=False)
    result=dict(r,outcome='EVALUATOR_TIMEOUT',evidence_complete=True,
                evaluation={k:v for k,v in ev.items() if k!='records'})
    return dict(status='OFFLINE_TIMEOUT_REASSESSED',checks=checks,result=result,
        original_outcome=r['outcome'],original_summary_preserved=True,rerun=False,
        scope='Simulation route timeout is a recorded terminal. Hold/passage evaluated independently; '
              'timeout is not automatically a successful recovery or a safety PASS.')
