"""Independent prospective labels; never read a tested method result."""
import json
import math
from pathlib import Path

def rows(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()]

def paired_prefix(reference,coast,release_frame):
    old={round(r['elapsed']*20):r for r in coast if not r['staging']}
    prefix=[r for r in reference if not r['staging'] and (release_frame is None or r['frame']<=release_frame)]
    missing=[];distance=[];speed=[];clock=[]
    for r in prefix:
        q=old.get(round(r['elapsed']*20))
        if q is None:missing.append(r['frame']);continue
        distance.extend(math.hypot(r[k]['x']-q[k]['x'],r[k]['y']-q[k]['y']) for k in ['ego','target'])
        speed.extend(abs(r[k]['speed']-q[k]['speed']) for k in ['ego','target'])
        clock.append(abs(r['elapsed']-q['elapsed']))
    ok=bool(prefix) and not missing and max(distance,default=1.)<=.25 and max(speed,default=1.)<=.2 and max(clock,default=1.)<=.001
    return dict(verified=ok,samples=len(prefix),missing_frames=missing,max_position_delta_m=max(distance,default=None),max_speed_delta_mps=max(speed,default=None),
        scope='Reference/coast sampled prefix before first permitted GT action; no post-fork input equivalence claim')

def intervention(case,scene,controls):
    by={r['frame']:r for r in controls}
    for r in scene:
        c=by.get(r['frame'],{})
        if r.get('staging') or not c.get('target_input_used'):continue
        actual=(c.get('returned_controls') or [{}])[0]
        nominal=(c.get('computed_but_unapplied_controls') or [{}])[0] or {}
        nominal_speed=case['ego_speed_mps']
        if case.get('turn_range_s') and case['turn_range_s'][0]<=r['ego_s']<=case['turn_range_s'][1]:nominal_speed=case.get('turn_speed_mps',nominal_speed)
        follow=c.get('reference_rule')=='GT_FOLLOW' and c.get('speed_command',nominal_speed)<=nominal_speed-.25
        braking=actual.get('brake',0)>=.5 and actual.get('brake',0)>=nominal.get('brake',0)+.25
        if follow or braking:
            return dict(frame=r['frame'],elapsed=r['elapsed'],rule=c.get('reference_rule'),
                reason='FOLLOW_SPEED_REDUCTION' if follow else 'HAZARD_BRAKE_ABOVE_NOMINAL',
                returned_control=actual,unused_nominal_control=nominal)
    return None

def classify(base_clean,probes):
    if not base_clean:return dict(label=None,reason='BASE_REFERENCE_NOT_QUALIFIED')
    if len(probes)!=3:return dict(label=None,reason='THREE_RESPONSE_DELAY_REPEATS_REQUIRED')
    if any(not p.get('execution_complete') or not p.get('prefix_verified') for p in probes):
        return dict(label=None,reason='EXECUTION_OR_PREFIX_UNRESOLVED')
    outcomes=[p.get('risk_outcome') for p in probes]
    if outcomes==['CLEAN_DELAYED_REFERENCE']*3:return dict(label='BOUNDARY',reason='FIXED_EXTRA_RESPONSE_DELAY_TOLERATED')
    if outcomes==['TARGET_CONTACT_WITH_DELAYED_REFERENCE']*3:return dict(label='HIGH',reason='BASE_FEASIBLE_BUT_FIXED_EXTRA_RESPONSE_DELAY_CONTACT')
    return dict(label=None,reason='MIXED_OR_UNRESOLVED_REFERENCE_OUTCOMES',outcomes=outcomes)
