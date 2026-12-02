"""Verify the declared one-time pre-trial moving condition from recorded evidence."""
import math


def audit(case,scene,receipt):
    spec=case.get('initial_velocity_setup')
    if not spec:return dict(applicable=False,verified=not bool(receipt),errors=[] if not receipt else ['UNDECLARED_INITIALIZATION'])
    errors=[]
    if len(scene)<41 or not all(r['staging'] for r in scene[:40]) or scene[40]['staging']:
        return dict(applicable=True,verified=False,errors=['INITIAL_FRAME_COVERAGE'])
    last,first=scene[39],scene[40]
    if spec.get('version')!='INITIAL_ENCOUNTER_STATE_V1' or spec.get('apply_after_settling_tick')!=40:errors.append('INITIAL_PROTOCOL')
    if receipt.get('version')!=spec['version'] or receipt.get('issued_at_last_settling_frame')!=last['frame'] or receipt.get('first_active_frame')!=first['frame'] or first['frame']!=last['frame']+1:errors.append('INITIAL_BOUNDARY')
    if receipt.get('position_resets')!=0 or receipt.get('active_frame_velocity_resets')!=0 or receipt.get('continuous_velocity_override') is not False:errors.append('INITIAL_AUTHORITY')
    records=receipt.get('records',[])
    if len(records)!=2 or {r.get('role') for r in records}!={'ego','target'}:errors.append('INITIAL_ROLES')
    for role in ['ego','target']:
        rr=next((r for r in records if r.get('role')==role),{})
        speed=0. if role=='target' and case.get('target_hold') else spec[role+'_mps']
        angle=math.radians(case[role+'_path'][0]['yaw'])
        expected=dict(x=speed*math.cos(angle),y=speed*math.sin(angle),z=0.)
        if rr.get('actor_id')!=first[role]['id'] or rr.get('requested_speed_mps')!=speed or any(abs(rr.get('velocity',{}).get(k,float('inf'))-v)>1e-7 for k,v in expected.items()):errors.append('INITIAL_REQUEST_'+role.upper())
        actual=first[role]
        if abs(actual['speed']-speed)>1.5 or abs(actual.get('vx',float('inf'))-expected['x'])>1.5 or abs(actual.get('vy',float('inf'))-expected['y'])>1.5:errors.append('INITIAL_OBSERVED_'+role.upper())
    return dict(applicable=True,verified=not errors,errors=errors,first_active_frame=first['frame'],
        scope='Declared moving state following static sensor warmup; measured speed and heading, not natural acceleration history')
