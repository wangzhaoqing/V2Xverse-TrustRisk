"""Audit actual SDL captures against the same run's native states and selected controls."""
import argparse
import bisect
import json
from pathlib import Path

import carla
import numpy as np


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit(cell,captures,require_turn=False,require_telemetry=False):
    shown=rows(captures/'bev_frames.jsonl')
    controls=rows(next(cell.glob('*_applied_control.jsonl')))
    control_frames={r['frame']:r for r in controls}
    control_steps={r['step']:r for r in controls}
    scene={r['frame']:r for r in rows(next(cell.glob('*_scene.jsonl')))}
    # Full planning proofs can dwarf the telemetry. Keep just the fields displayed.
    fields={}
    with (cell/'field_frames.jsonl').open() as stream:
        for line in stream:
            if line.strip():
                row=json.loads(line)
                fields[row['step']]={k:row[k] for k in ('level','gate','field_built','tracks','xy') if k in row}
    inputs={r['step']:r for r in rows(next(cell.glob('*_speed_audit.jsonl')))}
    decision_steps=sorted(inputs)
    field_steps=sorted(fields)
    telemetry_present=any(row.get('status') is not None for row in shown)
    verify_status=bool(require_telemetry or telemetry_present)
    levels_ok=True
    speed_errors=[]
    pose_errors=[];unobserved=[]
    for row in shown:
        if verify_status:
            status=row.get('status')
            step=control_frames[row['frame']]['step']
            idx=bisect.bisect_right(field_steps,step)-1
            expected_step=field_steps[idx] if idx>=0 else None
            expected_level=fields[expected_step]['level'] if expected_step is not None else None
            expected_frame=control_steps[expected_step]['frame'] if expected_step is not None else None
            levels_ok=bool(levels_ok and status is not None
                and status['level']==expected_level and status['decision_step']==expected_step
                and status['decision_frame']==expected_frame)
            if row['frame'] in scene and status is not None:
                speed_errors.append(abs(status['speed_mps']-scene[row['frame']]['ego']['speed']))
        # The scene recorder observes after tick; the first bootstrap display
        # precedes its first row. Do not compare it to a different world frame.
        if row['frame'] not in scene:
            unobserved.append(row['frame'])
            continue
        pose=scene[row['frame']]['ego']['transform']
        pose_errors.append(float(np.linalg.norm([row['x']-pose['x'],row['y']-pose['y']])))
    snapshots=[json.loads(p.read_text()) for p in sorted(captures.glob('bev_*.json'))]
    plan_errors=[];nose_errors=[];same_field=True;pngs=True;selected_match=True;selected_count=0
    for path,packet in zip(sorted(captures.glob('bev_*.json')),snapshots):
        pngs &= path.with_suffix('.png').is_file()
        frame,now,ego,x,y,yaw,actors=packet['state']
        outline=next(a[2] for a in actors if a[0]==ego)
        nose=np.asarray(outline[2])-.5*(np.asarray(outline[0])+outline[4])
        angle=np.degrees(np.arctan2(nose[1],nose[0]))
        nose_errors.append(float(abs((angle-yaw+180.)%360.-180.)))
        index=bisect.bisect_right(decision_steps,control_frames[frame]['step'])-1
        if index<0 or not packet['plan']:
            continue
        step=decision_steps[index]
        source_pose=scene[control_steps[step]['frame']]['ego']['transform']
        pose=carla.Transform(carla.Location(x=source_pose['x'],y=source_pose['y'],z=source_pose['z']),
            carla.Rotation(yaw=source_pose['yaw'],pitch=source_pose['pitch'],roll=source_pose['roll']))
        right,forward=pose.get_right_vector(),pose.get_forward_vector()
        basis=np.array([[right.x,forward.x],[right.y,forward.y]])
        origin=np.array([source_pose['x'],source_pose['y']])
        local=np.array(inputs[step]['input_waypoints'],dtype=float)
        local[:,1]*=-1.
        expected=origin+local.dot(basis.T)
        if np.shape(packet['plan'])!=expected.shape:
            same_field=False
        else:
            plan_errors.append(float(np.linalg.norm(expected-np.asarray(packet['plan']),axis=1).max()))
        risk=packet.get('risk')
        if risk is None:
            continue
        row=fields[risk['step']]
        same_field = bool(same_field and risk['step']==step and row['level']==2 and row['field_built']
                       and row['tracks']==risk['tracks'] and np.allclose(risk['origin'],origin)
                       and np.allclose(risk['basis'],basis))
        if row['gate']=='selected':
            selected_match = bool(selected_match and np.allclose(local,row['xy']))
            selected_count+=1
    angles=np.unwrap(np.radians([r['yaw'] for r in shown]))
    turn=float(np.degrees(np.ptp(angles)))
    checks=dict(every_control_frame=[r['frame'] for r in shown]==[r['frame'] for r in controls],
        consecutive_ticks=bool(shown) and all(b['frame']-a['frame']==1 for a,b in zip(shown,shown[1:])),
        snapshot_pose=bool(pose_errors) and max(pose_errors)<.005
            and (not unobserved or unobserved==[shown[0]['frame']]),
        ego_heading_up=bool(nose_errors) and max(nose_errors)<.1,
        exact_planning_field=same_field and bool(plan_errors),
        selected_plan_world_alignment=bool(plan_errors) and max(plan_errors)<1e-4,
        selected_field_control=selected_match,
        l2_only=all(r['field_step'] is None or fields[r['field_step']]['level']==2 for r in shown),
        expected_turn=not require_turn or turn>20.,actual_pngs=pngs and bool(snapshots),
        final_trustrisk_level=not verify_status or levels_ok,
        measured_ego_speed=not verify_status or bool(speed_errors) and max(speed_errors)<.005)
    return dict(checks=checks,frames=len(shown),captures=len(snapshots),
        selected_field_captures=selected_count,
        turning_observed=turn>20.,
        actual_yaw_range_deg=turn,max_own_pose_error_m=max(pose_errors,default=None),
        coobserved_pose_frames=len(pose_errors),unobserved_bootstrap_frames=unobserved,
        telemetry_present=telemetry_present,telemetry_required=require_telemetry,
        max_speed_error_mps=max(speed_errors,default=None),
        max_selected_plan_world_error_m=max(plan_errors,default=None),
        max_nose_heading_error_deg=max(nose_errors,default=None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cell',type=Path)
    parser.add_argument('--captures',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--require-turn',action='store_true',help='Require at least 20 degrees of measured ego turning')
    parser.add_argument('--require-telemetry',action='store_true',help='Require final TrustRisk level and same-frame measured ego speed')
    args=parser.parse_args()
    folder=args.captures or args.cell/'bev_capture'
    result=audit(args.cell,folder,args.require_turn,args.require_telemetry)
    (args.out or folder/'alignment_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if all(result['checks'].values()) else 2)


if __name__=='__main__':
    main()
