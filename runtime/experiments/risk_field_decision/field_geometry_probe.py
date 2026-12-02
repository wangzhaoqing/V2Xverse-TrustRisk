"""Offline geometry diagnosis at a recorded pose; not a closed-loop outcome."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import carla
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'simulation/leaderboard'))
from team_code.trustrisk import multilevel_decision as native
from team_code.trustrisk.types import TrajectoryPrediction
from l2_field.risk_planner import trajectories, search
from l2_field.corridor import stationary_group, outside_route, spatial_check
from l2_field.field import OccupancyField, oriented_extent
from compare import rows
from field_campaign import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell',type=Path,required=True)
    p.add_argument('--step',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--corridor',action='store_true',help='Inspect archived dual-source full-path recovery constraints')
    a=p.parse_args()
    senses=rows(next(a.cell.glob('*_perception.jsonl')))
    sense=senses[-1] if a.step is None else next(r for r in senses if r['context']['step']==a.step)
    step=sense['context']['step']
    control=next(r for r in rows(next(a.cell.glob('*_speed_audit.jsonl'))) if r['step']==step)
    pose=sense['context']['ego_pose']
    transform=carla.Transform(carla.Location(x=pose['x'],y=pose['y'],z=pose['z']),
                              carla.Rotation(yaw=pose['yaw'],pitch=pose['pitch'],roll=pose['roll']))
    road_map=carla.Map('Town05',(a.cell/'Town05_geometry.xodr').read_text())
    # Only the archived own pose/extent and public map are provided to the proxy.
    actor=NS(get_transform=lambda:transform,get_location=lambda:transform.location,
             get_world=lambda:NS(get_map=lambda:road_map),
             bounding_box=carla.BoundingBox(carla.Location(),carla.Vector3D(2.450841665,1.064162135,.755)))
    os.environ['TRUSTRISK_MODE']='perception'
    manager=native.MultiLevelDecisionManager({'mode':'perception','max_speed':8.})
    manager._current_ego_actor=actor;manager._current_ego_speed=control['ego_speed']
    manager._current_timestamp=sense['timestamp']
    manager._carla_state_cache={};manager._motion_state_cache={};manager._blocker_path_topology_cache={}
    manager._physical_predictions=[TrajectoryPrediction(**r) for r in sense['predictions']]
    public=json.loads((a.cell/'navigation_route.json').read_text())['route']
    points=np.array([[r['x'],r['y']] for r in public])
    delta=np.diff(points,axis=0);lengths=np.linalg.norm(delta,axis=1)
    lengths=np.maximum(lengths,1e-9);arc=np.r_[0.,np.cumsum(lengths)]
    pos=np.array([pose['x'],pose['y']])
    u=np.clip(np.sum((pos-points[:-1])*delta,axis=1)/lengths**2,0.,1.)
    index=np.argmin(np.linalg.norm(points[:-1]+u[:,None]*delta-pos,axis=1))
    start=arc[index]+u[index]*lengths[index]
    route_world=np.column_stack([np.interp(start+np.linspace(.8,8.,10),arc,points[:,i]) for i in (0,1)])
    route=manager._world_to_local(route_world,transform)
    path=native.PathCandidate('keep',route);path.nominal_speed=.1
    base=manager._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
    manager._evaluate_candidate(base,manager._physical_predictions,actor)
    if a.corridor:
        frame=next(r for r in rows(a.cell/'field_frames.jsonl') if r['step']==step)
        field=OccupancyField(frame['tracks'],manager.prediction_dt)
        held=frame.get('hold_recovery',{}).get('actor_id')
        target=np.array(route[-1],copy=True)
        if manager.planner_coord_order=='right_negative_forward':target[1]*=-1.
        reference,_=native.connected_reference(manager,actor,target,distance=18.)
        proof=outside_route(stationary_group(field,held),reference,manager._ego_extent()) if reference is not None else dict(ok=False,reason='map_reference')
        candidate,shift,incumbent,output=search(field,manager,native,route,base,0.,0.,
            recovery=True,speed_limit=1.,navigation_only=True,
            admit=lambda c:spatial_check(field,c,manager,native))
        result=dict(step=step,cell=str(a.cell),scope='Archived-pose dual-source geometry diagnosis; not a closed-loop outcome',
            corridor=proof,candidates=output,selected=None if candidate is None else candidate.name)
        save(a.out,result)
        print(json.dumps(dict(step=step,corridor=proof,selected=result['selected'],
            gates=dict(Counter(r['gate'] for r in output)),
            accepted=[r for r in output if r['gate']=='accepted']),indent=2))
        return
    tracks=[]
    for pred in manager._physical_predictions:
        geometry=sense['tracker_state'][str(pred.track_id)]
        polygon=manager._world_to_local(np.asarray(geometry['world_polygon']),transform)
        extent,yaw=oriented_extent(polygon)
        current,_=manager._current_position(pred,pred.positions,actor)
        tracks.append(dict(xy=np.vstack((current,pred.positions)).tolist(),
                           sigma=np.r_[pred.sigma[0],pred.sigma].tolist(),extent=extent,yaw=yaw,
                           confidence=pred.confidence))
    field=OccupancyField(tracks,manager.prediction_dt)
    output=[]
    for shift,c in trajectories(manager,native,base,route,False,1.5,True):
        manager._evaluate_candidate(c,manager._physical_predictions,actor)
        bounds=[native.validate_road(manager,b,actor) for b in c.execution_bounds]
        output.append(dict(path=c.name,speed=c.command_speed,shift=shift,
            admissible=c.metrics.admissible_safe,road=c.road_check,bounds=bounds,
            min_clearance=c.metrics.min_clearance if np.isfinite(c.metrics.min_clearance) else None,
            rejection=c.metrics.critical_actor.reason,
            fused_only_potential=field.score(c,manager.planner_dt,manager._ego_extent())))
    save(a.out,dict(step=step,cell=str(a.cell),scope='Offline pose/geometry diagnostic, fused-only potential; not dual-source or closed-loop validation',
                    candidates=output))
    safe=[r for r in output if r['admissible'] and r['road']['ok'] and all(b['ok'] for b in r['bounds'])]
    print(json.dumps(dict(step=step,candidates=len(output),physical_road_safe=len(safe),
                          road_reasons=dict(Counter(r['road']['reason'] for r in output)),safe=safe),indent=2))


if __name__=='__main__':
    main()
