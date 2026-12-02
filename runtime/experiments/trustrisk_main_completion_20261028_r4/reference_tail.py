"""Reference-only route end continuation. Native scoring is not edited."""
import math
from pathlib import Path
from suite_io import read,write

def arc(path):
    return sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(path,path[1:]))

def extend(world,carla,case,out):
    out=Path(out);receipt=out/'HELDOUT_REFERENCE_TAIL.json';path=case['ego_path']
    if receipt.exists():
        proof=read(receipt)
        if proof['original_path']!=path:raise ValueError('Reference tail original path changed')
    else:
        from endpoint_anchor import locate
        p=path[-1];wp=locate(world,carla,case,out)
        points=[];distance=0.;last=p;lane=(wp.road_id,wp.lane_id)
        for _ in range(20):
            q=[v for v in wp.next(.5) if not v.is_junction and str(v.lane_type)=='Driving' and (v.road_id,v.lane_id)==lane and abs((v.transform.rotation.yaw-wp.transform.rotation.yaw+180)%360-180)<10.]
            if len(q)!=1:raise ValueError('Reference tail has no unique same-lane Driving continuation')
            wp=q[0];tf=wp.transform;p=dict(x=tf.location.x,y=tf.location.y,z=tf.location.z,yaw=tf.rotation.yaw,road_id=wp.road_id,lane_id=wp.lane_id,section_id=wp.section_id,s=wp.s)
            points.append(p);distance+=math.hypot(p['x']-last['x'],p['y']-last['y']);last=p
            if distance>=4.:break
        if not 4.<=distance<=4.75:raise ValueError('Native reference tail length outside fixed4m bound')
        proof=dict(version='REFERENCE_NATIVE_ENDPOINT_CONTINUATION_V1',original_path=path,
            points=points,measured_arc_m=distance,actors_spawned=0,native_scoring_changed=False,
            reference_only=True,original_ego_route_changed=False)
        write(receipt,proof)
    # Reusing the old physical evidence requires that its controlled encounters
    # ended before either follower's end-of-path speed cap can differ.
    limits=[]
    for folder in sorted((out/'heldout_physical').glob('GHO_LAYOUT_01_reference_*')):
        rows=[__import__('json').loads(x) for x in (folder/'PHY_scene.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
        maximum=max(r['ego_s'] for r in rows)
        if maximum>=arc(path)-12.:raise ValueError('Prior physical reference reaches the changed endpoint braking zone')
        limits.append(dict(stage=folder.name,maximum_ego_s=maximum))
    if len(limits)!=3:raise ValueError('Three prior physical references required')
    write(out/'HELDOUT_REFERENCE_TAIL_REUSE.json',dict(original_path_arc_m=arc(path),unchanged_before_ego_s=arc(path)-12.,prior_references=limits,geometry_reselected=False))
    result=dict(case);result['reference_tracking_tail']=proof
    return result

def extend_or_record(world,carla,case,out,state):
    try:return extend(world,carla,case,out)
    except Exception as exc:
        state['errors'].append(dict(key='reserved_endpoint_construction',error=repr(exc),actors_spawned=0,model_runs=0))
        write(Path(out)/'state.json',state)
        return None
