import math

def update(previous,ego_s,speed,elapsed,conflict_s,arrival_s,window=(30.,53.),minimum_speed=.5):
    if previous is not None:return previous,'LATCHED',None
    if not all(math.isfinite(v) for v in [ego_s,speed,elapsed,conflict_s,arrival_s]) or arrival_s<=0:raise ValueError('Invalid trigger input')
    if not window[0]<=ego_s<=window[1]:return None,'OUTSIDE_APPROACH_WINDOW',None
    if speed<minimum_speed:return None,'SPEED_TOO_LOW',None
    eta=max(0.,conflict_s-ego_s)/speed
    if eta<=arrival_s:return elapsed,'CURRENT_SPEED_ETA',eta
    return None,'WAIT_ETA',eta
