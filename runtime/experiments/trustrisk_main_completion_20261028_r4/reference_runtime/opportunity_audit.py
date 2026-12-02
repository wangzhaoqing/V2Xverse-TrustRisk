"""Offline spatial association of real fused detector inputs; no control imports."""
import json
import math
from pathlib import Path

POLICY=dict(version='OFFLINE_FUSED_SPATIAL_V1',minimum_iou=.1,maximum_center_distance_m=2.,
            consecutive_max_gap_s=.25,required_consecutive_observations=2,
            scope='Association screen only; no risk threshold, source attribution or recognition guarantee')


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def polygon(points):
    unique=list({(float(p[0]),float(p[1])) for p in points})
    if len(unique)<3:return []
    x=sum(p[0] for p in unique)/len(unique);y=sum(p[1] for p in unique)/len(unique)
    return sorted(unique,key=lambda p:math.atan2(p[1]-y,p[0]-x))


def area(points):
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points,points[1:]+points[:1])))/2 if points else 0.


def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def iou(first,second):
    first=polygon(first);second=polygon(second);out=first[:]
    if not first or not second:return 0.
    for a,b in zip(second,second[1:]+second[:1]):
        inp=out;out=[]
        if not inp:break
        for s,e in zip(inp[-1:]+inp[:-1],inp):
            fs=cross(a,b,s);fe=cross(a,b,e)
            if (fs>=0)!=(fe>=0):
                u=fs/(fs-fe);out.append((s[0]+u*(e[0]-s[0]),s[1]+u*(e[1]-s[1])))
            if fe>=0:out.append(e)
    inter=area(out);union=area(first)+area(second)-inter
    return max(0.,min(1.,inter/union)) if union>1e-9 else 0.


def body(state):
    a=math.radians(state['yaw']);c=math.cos(a);s=math.sin(a)
    return [(state['x']+u*c-v*s,state['y']+u*s+v*c) for u,v in [(-state['ex'],-state['ey']),(state['ex'],-state['ey']),(state['ex'],state['ey']),(-state['ex'],state['ey'])]]


def world_box(box,pose):
    # Exact convention used by the pinned tracker: local [right, forward].
    if len(box)<4 or any(len(p)<2 for p in box):raise ValueError('Invalid detector box shape')
    a=math.radians(pose['yaw']);c=math.cos(a);s=math.sin(a)
    points=[(pose['x']+p[1]*c-p[0]*s,pose['y']+p[1]*s+p[0]*c) for p in box[:4]]
    if not all(math.isfinite(v) for p in points for v in p):raise ValueError('Nonfinite detector box')
    return polygon(points)


def associate(observation,scene):
    boxes=observation['inputs']['boxes'];scores=observation['inputs']['scores'];labels=observation['inputs']['labels']
    if not len(boxes)==len(scores)==len(labels):raise ValueError('Detector array length mismatch')
    pose=observation['context']['ego_pose'];target=scene['target'];matches=[]
    for index,box in enumerate(boxes):
        poly=world_box(box,pose)
        if not poly:continue
        center=(sum(x for x,y in poly)/len(poly),sum(y for x,y in poly)/len(poly))
        distance=math.hypot(center[0]-target['x'],center[1]-target['y']);overlap=iou(poly,body(target))
        if overlap>=POLICY['minimum_iou'] and distance<=POLICY['maximum_center_distance_m']:
            matches.append(dict(index=index,label=labels[index],score=scores[index],iou=overlap,center_distance_m=distance))
    # Multiple class-head boxes are retained as ambiguous; never choose a favourite.
    return dict(matches=matches,unambiguous=len(matches)==1,box_count=len(boxes))


def audit(scene,perception,timing):
    errors=[];index={r['frame']:r for r in scene};records=[]
    if len(index)!=len(scene):errors.append('Duplicate scene frame')
    motion=next((r for r in scene if r.get('target_motion_commanded') and r['target']['speed']>.2),None)
    event=motion['t'] if motion else None
    done=[r for r in timing if r.get('state')=='INFERENCE_COMPLETED']
    steps=[r['context']['step'] for r in perception]
    if not done or len(set(steps))!=len(steps) or sorted(steps)!=sorted(r['step'] for r in done):errors.append('Perception/inference step mismatch')
    previous=None;first=None;confirmed=None
    for obs in perception:
        ctx=obs['context'];row=index.get(ctx['frame'])
        if row is None:errors.append('Missing exact-frame scene observation');continue
        pose=ctx['ego_pose'];actual=row['ego']['transform']
        if abs(ctx['world_time']-row['t'])>1e-4 or math.hypot(pose['x']-actual['x'],pose['y']-actual['y'])>.01:
            errors.append('Pose/clock mismatch');continue
        if obs.get('nonfinite_paths'):errors.append('Nonfinite perception values');continue
        result=associate(obs,row);time=row['t'];active=event is not None and time>=event
        record=dict(frame=row['frame'],step=ctx['step'],world_time=time,elapsed=row['elapsed'],after_observed_motion=active,**result)
        records.append(record)
        if active and result['unambiguous']:
            if first is None:first=record
            if previous is not None and 0<time-previous['world_time']<=POLICY['consecutive_max_gap_s'] and confirmed is None:confirmed=record
            previous=record
        else:previous=None
    return dict(status='OBSERVATION_AUDITED' if not errors else 'EVIDENCE_INCOMPLETE',errors=sorted(set(errors)),policy=POLICY,
        records=records,first_single_spatial_match=first,first_two_observation_confirmation=confirmed,
        motion_world_time=event,target_detection_status='SPATIALLY_ASSOCIATED_FUSED_BOX' if first else 'NO_UNAMBIGUOUS_POST_MOTION_MATCH_OBSERVED',
        source_attribution='UNRESOLVED_INTERMEDIATE_FUSION',legal_approval=False,risk_level=None,
        information_constrained_feasibility='NOT_YET_TESTED',G0_G1='NOT_APPROVED',
        caveat='Offline GT association never enters control. Matching is not semantic correctness, source identity, occlusion proof or a successful information-limited avoidance experiment.')


def audit_folder(folder,label,case):
    folder=Path(folder);scene=rows(folder/(label+'_scene.jsonl'));perception=rows(folder/(label+'_perception.jsonl'));timing=rows(folder/(label+'_timing.jsonl'))
    result=audit(scene,perception,timing)
    result.update(candidate_id=case['candidate_id'],family=case['family'])
    active=next((r for r in scene if not r['staging']),None)
    prewarm=[r for r in perception if active is not None and r['context']['world_time']<active['t']]
    result['prewarm']=dict(inference_frames_before_ego_staging_ends=len(prewarm),
        policy='Witness only: sensor bootstrap 8 ticks, native inference during remaining 40-tick settling; independent driver brakes throughout staging',
        deployed_method_warmup_equivalence='NOT_ESTABLISHED')
    end_path=folder/(label+'_scene_end.json')
    end=json.loads(end_path.read_text()) if end_path.exists() else {}
    contact=min((r['t'] for r in end.get('collision_events',[])),default=None)
    first=result['first_two_observation_confirmation']
    result['confirmed_match_to_first_callback_s']=None if first is None or contact is None else contact-first['world_time']
    result['timing_margin_scope']='Observation-to-callback time only; not braking reaction budget or proof of avoidability'
    (folder/'opportunity.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    return {k:v for k,v in result.items() if k!='records'}
