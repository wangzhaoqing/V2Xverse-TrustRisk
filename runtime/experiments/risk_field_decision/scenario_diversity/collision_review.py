"""Evidence-based collision annotations, separate from raw collision counts."""
import json
import math
import re
from pathlib import Path


def review(folder, result):
    folder=Path(folder)
    rows=[]
    for line in (folder/'decision_hud.jsonl').open() if (folder/'decision_hud.jsonl').exists() else []:
        try:rows.append(json.loads(line))
        except ValueError:pass
    events=[]
    for record in result.get('native_records',[]):
        infractions=record.get('infractions',{})
        for kind in ('collisions_vehicle','collisions_pedestrian','collisions_layout'):
            for text in infractions.get(kind,[]):
                actor_match=re.search(r'id=(\d+)',text);time_match=re.search(r'at time=([\d.]+)',text)
                actor_id=int(actor_match.group(1)) if actor_match else None
                seconds=float(time_match.group(1)) if time_match else None
                history=[r for r in rows if seconds is not None and r.get('step') is not None
                    and seconds-2.<=float(r['step'])*.05<=seconds+.05]
                speeds=[float(r['speed_mps']) for r in history if r.get('speed_mps') is not None]
                stationary=bool(len(speeds)>=35 and max(speeds)<.1)
                last=history[-1] if history else {};scene=last.get('scene');relative=None
                if scene and actor_id is not None:
                    other=next((a for a in scene[6] if a[0]==actor_id),None)
                    if other:
                        yaw=math.radians(scene[5]);dx,dy=other[1][0]-scene[3],other[1][1]-scene[4]
                        relative=dict(forward_m=dx*math.cos(yaw)+dy*math.sin(yaw),
                                      lateral_m=-dx*math.sin(yaw)+dy*math.cos(yaw))
                events.append(dict(native_event=text,kind=kind,actor_id=actor_id,time_s=seconds,
                    ego_stationary_previous_2s=stationary,other_relative_at_contact=relative,
                    annotation=('Other actor contacted a stationary ego; prior right-of-way and stopping position still require review.'
                        if stationary else 'Review both trajectories, right-of-way and prior ego actions.'),
                    responsibility='undetermined',
                    evidence=['decision_hud.jsonl','interaction_progress.jsonl','result.json']))
    # A reviewed external-caused event can be excluded from the *ego-caused*
    # metric only. Never remove it from total collisions or zero-collision rate.
    manual=folder/'collision_responsibility_review.json'
    verified=json.loads(manual.read_text()) if manual.exists() else {}
    for event in events:
        entry=verified.get(event['native_event'],{})
        if entry.get('decision') in ('ego_caused','external_caused') and entry.get('evidence') and entry.get('reviewer'):
            event['responsibility']=entry['decision'];event['review']=entry
    counts={k:sum(e['responsibility']==k for e in events) for k in ('ego_caused','external_caused','undetermined')}
    value=dict(raw_collision_events=result.get('collision_count',0),responsibility_counts=counts,events=events,
        zero_collision_metric_unchanged=True,not_an_automatic_legal_fault_determination=True)
    (folder/'collision_annotations.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    return value
