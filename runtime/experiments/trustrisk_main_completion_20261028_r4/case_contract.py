"""Shared schema checks before any actor/model launch."""
import math

def validate(case):
    required=['candidate_id','family','opendrive_sha256','ego_blueprint','target_blueprint','ego_path','ego_route','target_path','rsu_camera','ego_speed_mps','target_speed_mps','ego_start_delay_s']
    if case.get('family')=='GHO':required+=['start_delay_s','trigger_distance_m','origin']
    missing=[k for k in required if k not in case]
    if missing:raise ValueError('Missing complete runtime fields: '+str(missing))
    if any(len(case[k])<2 for k in ['ego_path','ego_route','target_path']):raise ValueError('Incomplete actor route')
    pose=case['rsu_camera']
    if any(k not in pose or not isinstance(pose[k],(int,float)) or not math.isfinite(pose[k]) for k in ['x','y','z']):raise ValueError('RSU position is missing or nonfinite')
    return True
