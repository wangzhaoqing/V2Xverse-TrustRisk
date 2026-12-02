"""Fixed cross-family development pool and auditable M1 selection."""
import hashlib,json,math
from pathlib import Path

IDS=['T'+str(i) for i in range(6)]
NORMAL=['GHO_L','GHO_B','ULT_P0','ULT_P1','IVI_L','IVI_B','CUT_L','CUT_B','RTV_P0','RTV_P1']
RECOVERY=['R1A','R1B','R2A','R2B','R3A','R3B']
POOL=NORMAL+RECOVERY
NEGATIVE=['GHO_L','IVI_L','CUT_L']
EXPECTED_HOLD=['R1B','R2A','R3B']

def config_file(here,search_id):
    if search_id not in IDS:raise ValueError('Unregistered M1 candidate')
    p=Path(here)/'configs'/(search_id+'.json');c=json.loads(p.read_text(encoding='utf8'))
    expected=[(t,m) for t in [1.,1.5,2.] for m in [0.,.3]][IDS.index(search_id)]
    if (c['ttc_s'],c['clearance_m'])!=expected or c['release_s']!=.5 or c['search_id']!=search_id:raise ValueError('M1 grid changed')
    return p

def observation(case,condition,result,closeout):
    ev=result.get('evaluation',{});outcome=result['outcome']
    if case in RECOVERY:
        if ev.get('status')!='OFFLINE_EVIDENCE_EVALUATED':raise ValueError('Missing independent recovery evaluation')
    elif closeout.get('status')!='SAMPLED_EVIDENCE_REVIEW' or closeout.get('frame_gap_count'):
        raise ValueError('Missing/invalid common closeout metrics')
    collision=outcome in ['COLLISION','EGO_ROLLOVER'] or bool(result.get('scene_end',{}).get('collision_events')) or bool(result.get('sampled_overlap_count')) or bool(ev.get('sampled_contact_frames'))
    road=bool(result.get('outside_driving_sample_count')) or bool(ev.get('raw_road_query_anomaly_frames'))
    if case in EXPECTED_HOLD:mission=bool(ev.get('declared_no_path_safe_hold_observed')) and not collision
    else:mission=outcome in ['ROUTE_COMPLETED','BOTH_PATHS_COMPLETED'] and not collision
    group=case[:2] if case in RECOVERY else case.split('_')[0]
    stop=closeout.get('total_post_motion_stop_s',0.) if case in NEGATIVE else 0.
    if not math.isfinite(float(stop or 0.)) or float(stop or 0.)<0:raise ValueError('Invalid unnecessary-stop metric')
    delay=ev.get('recovery_delay_s',closeout.get('geometric_resume_delay_s'))
    return dict(case=case,condition=condition,group=group,collision=int(collision),road=int(road),mission_failure=int(not mission),negative_stop_s=float(stop or 0.),recovery_delay_s=delay,outcome=outcome)

def score(records,conditions=('C0',)):
    expected={(c,'C0') for c in POOL}|({(c,'C1') for c in NORMAL} if 'C1' in conditions else set())
    if {(r['case'],r['condition']) for r in records}!=expected or len(records)!=len(expected):raise ValueError('Incomplete/duplicate development pool; selection prohibited')
    groups={g:[r for r in records if r['group']==g] for g in sorted({r['group'] for r in records})}
    def macro(k):return sum(sum(r[k] for r in rs)/len(rs) for rs in groups.values())/len(groups)
    # Fixed lexicographic safety -> mission -> unnecessary stops. No best-run selection.
    return tuple(macro(k) for k in ['collision','road','mission_failure','negative_stop_s'])

def rank(records_by_config,conditions=('C0',)):
    return sorted(records_by_config,key=lambda cid:score(records_by_config[cid],conditions)+(IDS.index(cid),))
