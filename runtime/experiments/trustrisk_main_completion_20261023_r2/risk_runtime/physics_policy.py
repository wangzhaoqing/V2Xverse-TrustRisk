"""Pure independent-reference action and recorded-control replay."""
from qualification import reference_action
from motion import Follower
from ego_tracking import EgoFollower
from cut_reference import tail_anchor,continued_progress

def nominal(case,row):
    turn=case.get('turn_range_s')
    return case.get('turn_speed_mps',case['ego_speed_mps']) if turn and turn[0]<=row['ego_s']<=turn[1] else case['ego_speed_mps']

def action(case,row,mode,clock,station=None):
    speed=nominal(case,row);brake=bool(row['staging']);rule='STAGING' if brake else 'NO_HAZARD_AVOIDANCE';used=False
    if not brake and mode!='coast' and row.get('active',True):
        wanted,hold,rule=reference_action(case,dict(row,target_on_ego_s=station))
        if (hold or case['family']=='CUT' and wanted<=speed-.25) and clock is None:clock=dict(frame=row['frame'],elapsed=row['elapsed'])
        used=mode=='reference' or clock is not None and row['elapsed']>=clock['elapsed']+.4-1e-6
        if used:speed=wanted;brake=hold
    return speed,brake,rule,used,clock

def replay(case,rows,mode):
    driver=(EgoFollower if case['family']=='RTV' else Follower)(case['ego_path']);projector=Follower(case['ego_path']);anchor=tail_anchor(case) if case['family']=='CUT' else None;clock=None;bad=[]
    for r in rows:
        station=None
        if not r['staging'] and mode!='coast':
            projector.index=min(range(len(case['ego_path'])-1),key=lambda k:(case['ego_path'][k]['x']-r['target']['x'])**2+(case['ego_path'][k]['y']-r['target']['y'])**2)
            station,_=projector.locate(r['target'])
            if anchor:station=continued_progress(anchor,r['target_s'],station)
        speed,brake,rule,used,clock=action(case,r,mode,clock,station)
        control,_,_,_=driver.command(r['ego'],speed,brake)
        if rule!=r['reference_rule'] or used!=r['delayed_reference_released'] or any(abs(v-r['issued_control'][k])>1e-6 for k,v in control.items()):bad.append(r['frame'])
    return bad
