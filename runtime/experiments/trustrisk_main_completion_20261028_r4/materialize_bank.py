"""Read-only native lane prefix construction, fixed before new dynamic outcomes."""
import math,shutil
from pathlib import Path
from suite_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent


def prefix(world,carla,case,distance):
    path=case['ego_path'];p=path[0]
    wp=world.get_map().get_waypoint(carla.Location(x=p['x'],y=p['y'],z=p['z']),project_to_road=False,lane_type=carla.LaneType.Driving)
    if wp is None:raise ValueError('IVI approach anchor is outside Driving')
    if math.hypot(wp.transform.location.x-p['x'],wp.transform.location.y-p['y'])>.25:raise ValueError('IVI anchor would require lane snapping')
    backwards=[];measured=0.;last=p
    # Native waypoint distances may follow road-reference station; measure the
    # curved lane-centre arc instead of assuming20 steps always mean10 metres.
    for _ in range(int(math.ceil(distance/.5))*2+2):
        choices=[q for q in wp.previous(.5) if not q.is_junction and str(q.lane_type)=='Driving' and abs((q.transform.rotation.yaw-wp.transform.rotation.yaw+180)%360-180)<10.]
        if len(choices)!=1:raise ValueError('No unique continuous Driving predecessor for full IVI warm approach')
        wp=choices[0];tf=wp.transform
        point=dict(x=tf.location.x,y=tf.location.y,z=tf.location.z,yaw=tf.rotation.yaw,road_id=wp.road_id,lane_id=wp.lane_id,section_id=wp.section_id,s=wp.s)
        backwards.append(point);measured+=math.hypot(point['x']-last['x'],point['y']-last['y']);last=point
        if measured>=distance:break
    prefix_path=list(reversed(backwards));joined=prefix_path+[p]
    shift=sum(math.hypot(a['x']-b['x'],a['y']-b['y']) for a,b in zip(joined,joined[1:]))
    if not distance<=shift<=distance+.75:raise ValueError('Unexpected measured IVI prefix arc')
    case=dict(case);case['ego_path']=prefix_path+path
    for key in ['conflict_ego_s','post_turn_gate_ego_s','target_release_ego_s','reference_hold_ego_s']:
        if case.get(key) is not None:case[key]+=shift
    if case.get('turn_range_s'):case['turn_range_s']=[v+shift for v in case['turn_range_s']]
    case['ego_route']=case['ego_path'][::10]
    if case['ego_route'][-1]!=case['ego_path'][-1]:case['ego_route'].append(case['ego_path'][-1])
    case['prefix_construction']=dict(version='NATIVE_UNIQUE_DRIVING_PREDECESSOR_10M_V1',measured_arc_m=shift,actors_spawned=0)
    return case


def materialize(world,carla,out):
    out=Path(out);manifest=out/'CANDIDATE_BANK.json'
    if manifest.exists():
        entries=read(manifest);verify(out,{e['file']:e['sha256'] for e in entries});return entries
    entries=[];errors=[]
    for item in read(HERE/'CANDIDATE_BANK.json'):
        case=read(HERE/item['file'])
        try:
            if case.get('construction_prefix_m'):case=prefix(world,carla,case,case['construction_prefix_m'])
            target=out/'candidate_bank'/(case['candidate_id']+'.json');write(target,case)
            entries.append(dict(item,file=target.relative_to(out).as_posix(),sha256=sha(target)))
        except Exception as exc:errors.append(dict(candidate_id=item['candidate_id'],error=repr(exc)))
    write(out/'BANK_CONSTRUCTION.json',dict(actors_spawned=0,model_runs=0,errors=errors,constructed=len(entries),selected_by_method_results=False))
    write(manifest,entries);return entries
