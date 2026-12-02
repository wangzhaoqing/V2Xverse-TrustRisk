"""Shared environment trigger, used identically by calibration and online scene.

Only target release is controlled; no prediction, method identity or ego actuation.
"""
import hashlib,json,math

def identity(case):
    payload={k:case[k] for k in ['family','ego_path','ego_route','target_path','target_speed_mps','online_contract']}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def validate(case):
    c=case['online_contract']
    if c['version']!='ENV_TIMING_V1' or c['family']!=case['family']:raise ValueError('Invalid online contract identity')
    if case.get('target_hold') or case['target_start_delay_s']!=0 or case['ego_start_delay_s']!=0:raise ValueError('No hidden hold/delay allowed in timing candidates')
    if case['family']=='ULT':
        budget=c['measured_target_arrival_s']+c['arrival_bias_s']
        if not math.isfinite(budget) or budget<=0 or c['release_window_s'][0]>=c['release_window_s'][1]:raise ValueError('Invalid ETA budget/window')
    elif case['family']=='RTV':
        if not 0<c['release_ego_s']<case['reference_hold_ego_s']<case['conflict_ego_s']:raise ValueError('Release must precede reference hold/conflict')
    else:raise ValueError('Unsupported family')
    return identity(case)

def release_step(case,previous,ego_s,ego_speed,now):
    c=case['online_contract']
    if not all(math.isfinite(x) for x in [ego_s,ego_speed,now]):raise ValueError('Nonfinite trigger observation')
    if previous is not None:return previous,'LATCHED',None
    if case['family']=='ULT':
        if not c['release_window_s'][0]<=ego_s<=c['release_window_s'][1]:return None,'OUTSIDE_WINDOW',None
        if ego_speed<c['minimum_trigger_speed_mps']:return None,'SPEED_TOO_LOW',None
        eta=max(0.,case['conflict_ego_s']-ego_s)/ego_speed
        return (now,'CONTRACT_ETA',eta) if eta<=c['measured_target_arrival_s']+c['arrival_bias_s'] else (None,'WAIT_ETA',eta)
    return (now,'CONTRACT_PROGRESS',None) if ego_s>=c['release_ego_s'] else (None,'WAIT_PROGRESS',None)

def audit(case,rows):
    expected=validate(case);last=None;errors=[];release=None
    for r in rows:
        if r.get('staging'):continue
        last,reason,eta=release_step(case,last,r['ego_s'],r['ego']['speed'],r['t'])
        if r.get('online_contract_sha256')!=expected or r.get('active')!=(last is not None):errors.append(r['frame'])
        if (last is None)!=(r.get('trigger_time') is None) or last is not None and abs(last-r['trigger_time'])>1e-6:errors.append(r['frame'])
        if release is None and last is not None:release=dict(frame=r['frame'],elapsed=r['elapsed'],ego_s=r['ego_s'],ego_speed=r['ego']['speed'])
    return dict(contract_sha256=expected,records=sum(not r.get('staging') for r in rows),errors=sorted(set(errors)),first_release=release,
                binding_verified=any(not r.get('staging') for r in rows) and not errors,release_observed=release is not None,
                scope='Scenario target timing only; not a risk label or algorithm success')
