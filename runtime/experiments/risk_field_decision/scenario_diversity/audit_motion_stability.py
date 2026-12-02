"""Offline only: compare observed CV jitter and causal robust center slopes.

Simulator observations are evaluation labels here, never online planner inputs.
This diagnostic does not replace forecasts or certify a safer motion model.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import statistics


def robust_slope(history):
    samples=list(history)
    slopes=[[],[]]
    for i,(ta,pa) in enumerate(samples):
        for tb,pb in samples[i+1:]:
            if tb-ta<1e-6:continue
            for axis in (0,1):slopes[axis].append((pb[axis]-pa[axis])/(tb-ta))
    if not slopes[0]:return None
    return [statistics.median(values) for values in slopes]


def adaptive_slope(history):
    samples=list(history)
    if len(samples)<3:return robust_slope(samples)
    velocities=[]
    for (ta,pa),(tb,pb) in zip(samples[-3:],samples[-2:]):
        if tb-ta<=1e-6:return robust_slope(samples)
        velocities.append([(pb[i]-pa[i])/(tb-ta) for i in (0,1)])
    a,b=velocities
    na,nb=math.hypot(*a),math.hypot(*b)
    consistent=(min(na,nb)>.15 and sum(x*y for x,y in zip(a,b))/(na*nb)>.75)
    return robust_slope(samples[-3:] if consistent else samples)


def audit(folder,track_id,adaptive=False):
    hud={}
    with (folder/'decision_hud.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('scene'):hud[row['step']]=row['scene']
    history=deque(maxlen=7);last=None;observations=[]
    with (folder/'field_frames.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);scene=hud.get(row['step'])
            if scene is None:continue
            track=next((t for t in row.get('tracks',[]) if t['source']=='fused' and t['id']==track_id),None)
            if track is None:continue
            angle=math.radians(scene[5]);si,co=math.sin(angle),math.cos(angle)
            right,forward=track['xy'][0]
            point=[scene[3]-si*right+co*forward,scene[4]+co*right+si*forward]
            dt=float(row.get('dt',.2))
            vr,vf=[(track['xy'][1][i]-track['xy'][0][i])/dt for i in (0,1)]
            velocity=[-si*vr+co*vf,co*vr+si*vf]
            now=row['now']
            if history and now-history[-1][0]>.6:history.clear();last=None
            history.append((now,point));fit=(adaptive_slope if adaptive else robust_slope)(history)
            nearby=sorted((math.hypot(xy[0]-point[0],xy[1]-point[1]),aid,xy)
                          for aid,xy,_ in scene[6] if aid!=scene[2])
            if not nearby or nearby[0][0]>2.:last=None;continue
            distance,actor,actual=nearby[0]
            if last and last[1]==actor and 0.<now-last[0]<=.4 and fit is not None:
                truth=[(actual[i]-last[2][i])/(now-last[0]) for i in (0,1)]
                error=lambda v:math.hypot(v[0]-truth[0],v[1]-truth[1])
                observations.append(dict(now=now,actor=actor,match_distance_m=distance,
                    actual_speed_mps=math.hypot(*truth),raw_error_mps=error(velocity),
                    robust_error_mps=error(fit),raw_velocity=velocity,robust_velocity=fit,
                    window_seconds=now-history[0][0],history_points=len(history)))
            last=(now,actor,actual)
    subsets={}
    for name,predicate in [('all',lambda r:True),('slow_actor',lambda r:r['actual_speed_mps']<.5),
                           ('moving_actor',lambda r:r['actual_speed_mps']>2.)]:
        values=[r for r in observations if predicate(r)]
        subsets[name]=dict(samples=len(values),
            raw_velocity_mae_mps=statistics.mean(r['raw_error_mps'] for r in values) if values else None,
            robust_velocity_mae_mps=statistics.mean(r['robust_error_mps'] for r in values) if values else None)
    return dict(track_id=track_id,adaptive=adaptive,subsets=subsets,observations=observations,
        scope='Causal seven-point center slope, offline diagnostic only. GT nearest actor association is evaluation-only and imperfect.',
        deployment_ready=False,
        required_before_native_use=['All actual actors retained; no relaxation of contact/road thresholds',
            'Test real rear closing, acceleration onset, cut-in and VRUs; quantify lag and missed conflicts',
            'Treat shape/association changes explicitly and retain uncertainty and immediate-danger response'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    parser.add_argument('--track',type=int,default=9)
    parser.add_argument('--adaptive',action='store_true');args=parser.parse_args()
    result=audit(args.folder,args.track,args.adaptive)
    (args.folder/('motion_stability_audit_track'+str(args.track)+('_adaptive' if args.adaptive else '')+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['subsets'],indent=2))
