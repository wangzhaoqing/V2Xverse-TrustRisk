"""Offline centre-crossing timing, not legal occupancy or collision proof."""
import json

def review(case,rows):
    rows=[r for r in rows if not r.get('staging')]
    def first(predicate):
        r=next((r for r in rows if predicate(r)),None)
        return None if r is None else r['elapsed']
    ego=first(lambda r:r['ego_s']>=case['conflict_ego_s'])
    target=first(lambda r:r['target_s']>=case['conflict_target_s'])
    motion=first(lambda r:r.get('target_motion_commanded') and r['target_s']>1. and r['target']['speed']>.15)
    active=next((r for r in rows if r.get('active')),None)
    yaw0=case.get('ego_path',[{'yaw':0.}])[0]['yaw']
    turn=first(lambda r:abs((r['ego']['yaw']-yaw0+180)%360-180)>=10) if rows and 'ego' in rows[0] and 'yaw' in rows[0]['ego'] else None
    return dict(trigger_status='TRIGGERED' if active else 'NOT_TRIGGERED',first_active_ego_speed=None if active is None else active.get('ego',{}).get('speed'),first_active_eta_s=None if active is None else active.get('estimated_ego_arrival_s'),first_active_elapsed=None if active is None else active['elapsed'],first_active_ego_s=None if active is None else active['ego_s'],turn_10deg_elapsed=turn,ego_centre_crossing_s=ego,target_centre_crossing_s=target,target_progress_motion_s=motion,
        centre_arrival_gap_s=None if ego is None or target is None else target-ego,
        target_not_arrived_before_episode_end=target is None,
        scope='Centre crossing only. Use closeout body occupancy and collision/road records together; no automatic interaction pass.',automatic_pass=False)

def collect(out,cells):
    result=[]
    for c in cells:
        if not c.get('stage'):continue
        stage=out/c['stage'];site=stage/'site.json';paths=list(stage.glob('*_scene.jsonl'))
        if not site.exists() or len(paths)!=1:continue
        rows=[json.loads(s) for s in paths[0].read_text().splitlines() if s.strip()]
        result.append(dict(candidate_id=c['candidate_id'],method=c['method'],condition=c['condition'],timing=review(json.loads(site.read_text()),rows)))
    return dict(cells=result,scenario_revision='ULT_ARRIVAL_WINDOW_DEV1',formal_runs=0)
