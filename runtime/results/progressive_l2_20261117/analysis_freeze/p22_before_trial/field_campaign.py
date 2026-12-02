"""Matched original-CARLA trials for the baseline and time-indexed field planner."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from compare import digest, rows, summarize
from campaign import recovery_task, stop_bouts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEVELOPMENT = ('GHO_Q09','CUT_Q01','IVI_Q01','ULT_Q01','R3A_F01','RTV_Q08')
VALIDATION = ('RTV_Q01','GHO_Q12','CUT_Q06','IVI_Q09','ULT_Q08','R1A_F01','R2A_F01','R3A_F02')


def case_splits(root):
    """Bind later iterations to their predeclared, non-overlapping case lists."""
    plan = Path(root)/'evaluation_plan.json'
    if not plan.exists():
        return DEVELOPMENT, VALIDATION
    data = json.loads(plan.read_text())
    development, validation = tuple(data['development']), tuple(data['validation'])
    if (not development or not validation or len(set(development)) != len(development)
            or len(set(validation)) != len(validation) or set(development)&set(validation)):
        raise ValueError('Evaluation splits must be non-empty, unique and disjoint')
    return development, validation


def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))
    temp.replace(path)


def diagnostic_file(folder, revision):
    # Keep copied native evidence, including its original derived report,
    # byte-identical to the reuse manifest. New analyses get their own name.
    folder = Path(folder)
    name = 'diagnostics_'+revision+'.json' if (folder/'EVIDENCE_REUSE.json').exists() else 'diagnostics.json'
    return folder/name


def snapshot(source,dest):
    if not dest.exists():
        dest.mkdir(parents=True)
        for name in ('risk_field.py','planning.py','live_policy.py','single_source.py'):
            shutil.copyfile(str(source/name),str(dest/name))
        shutil.copytree(str(source/'l2_field'),str(dest/'l2_field'),
                        ignore=shutil.ignore_patterns('__pycache__','test_*.py'))
        files=list(dest.rglob('*.py'))
        if (source/'policy_manifest.json').is_file():
            shutil.copyfile(str(source/'policy_manifest.json'),str(dest/'policy_manifest.json'))
            files.append(dest/'policy_manifest.json')
        save(dest/'identity.json',{str(f.relative_to(dest)):digest(f) for f in files})
    identity=json.loads((dest/'identity.json').read_text())
    assert all(digest(dest/name)==h for name,h in identity.items()),'Policy snapshot changed'
    return identity


def body_surface(folder,road_map):
    import carla
    invalid=[]
    observed=rows(next(folder.glob('*road_occupancy.jsonl')))
    for record in observed:
        if record['all_sampled_points_driving']:
            continue
        for corner in [record['center']]+record['corners']:
            if corner['driving']:
                continue
            nearest=road_map.get_waypoint(carla.Location(x=corner['x'],y=corner['y']),project_to_road=True)
            candidates=[] if nearest is None else [nearest,nearest.get_left_lane(),nearest.get_right_lane()]
            covered=False
            for lane in candidates:
                if lane is None or str(lane.lane_type).lower()!='driving':
                    continue
                transform=lane.transform
                dx,dy=corner['x']-transform.location.x,corner['y']-transform.location.y
                right,forward=transform.get_right_vector(),transform.get_forward_vector()
                if abs(dx*right.x+dy*right.y)<=lane.lane_width*.5 and abs(dx*forward.x+dy*forward.y)<=.05:
                    covered=True
                    break
            if not covered:
                invalid.append(dict(frame=record['frame'],corner=corner))
    return invalid


def measure(folder,road_map,summary=None):
    # The live runner can supply the independent audit it just computed.
    report=summarize(folder) if summary is None else dict(summary, checks=dict(summary['checks']))
    scene=rows(next(folder.glob('*scene.jsonl')))
    files=Path(json.loads((folder/'evaluator_process.json').read_text())['result_root']).rglob('results.json')
    records=[r for f in files for r in json.loads(f.read_text())['_checkpoint']['records']]
    end=json.loads(next(folder.glob('*scene_end.json')).read_text())
    site=json.loads((folder/'site.json').read_text())
    formal=None
    task=None
    if 'recovery_schedule' in site:
        task,formal=recovery_task(folder,site,scene,records,end,all(report['checks'].values()),report['condition'])
    report['physical_offroad']=body_surface(folder,road_map)
    from observed_surface import audit_observed_surface
    dense=audit_observed_surface(folder,road_map)
    if dense is not None:
        report['corner_physical_offroad']=list(report['physical_offroad'])
        report['observed_full_body_surface']=dense
        report['physical_offroad']+=dense['invalid']
        report['checks']['observed_full_body_surface_complete']=dense['complete'] is True
    report['task']=task
    report['formal']=formal
    terminal=end.get('terminal') or {}
    report['scene_valid']=not str(terminal.get('reason','')).startswith('INVALID_')
    report['evidence_ok']=all(report['checks'].values()) and report['scene_valid']
    report['safe']=not any(report['collisions'].values()) and report['overlap_frames']==0 and not report['physical_offroad']
    complete=report['native_status']=='Completed' and report['route_pct']>=99.99
    prescribed=task['prescribed_task_completed'] if task else complete
    report['task_complete']=bool(report['evidence_ok'] and report['safe'] and prescribed
                                 and (complete or (task and task['task']=='SAFE_HOLD')))
    bouts=stop_bouts(scene)
    report['longest_stop_s']=max(bouts,default=0.)
    gates={}
    searched=0
    with (folder/'field_frames.jsonl').open() as stream:
        for line in stream:
            if line.strip():
                frame=json.loads(line)
                gate=frame['gate']
                gates[gate]=gates.get(gate,0)+1
                searched+=int(frame.get('planner') is not None and bool(frame.get('candidates')))
    report.update(field_selected=gates.get('selected',0),field_searched=searched,field_reasons=gates)
    return report


def aggregate(root):
    records=[]
    for f in sorted(root.glob('*/C?/*/measurement.json')):
        r=json.loads(f.read_text());r['folder']=str(f.parent);records.append(r)
    pairs=[]
    for key in sorted({(r['case'],r['condition']) for r in records}):
        pair={r['revision']:r for r in records if (r['case'],r['condition'])==key}
        baseline=pair.get('baseline')
        for revision,new in pair.items():
            if revision=='baseline' or baseline is None:
                continue
            paired=all(new.get(k)==baseline.get(k) for k in ('site_sha256','route_sha256','model_hashes'))
            p=dict(case=key[0],condition=key[1],revision=revision,paired=paired,
                   baseline_task=baseline.get('task_complete',False),new_task=new.get('task_complete',False),
                   baseline_safe=baseline.get('safe',False),new_safe=new.get('safe',False),
                   baseline_selected=baseline.get('field_selected',0),new_selected=new.get('field_selected',0))
            if (baseline.get('native_status')=='Completed' and new.get('native_status')=='Completed'
                    and baseline.get('task_complete') and new.get('task_complete')):
                p.update(baseline_time=baseline['game_s'],new_time=new['game_s'],
                         delta_time=new['game_s']-baseline['game_s'],baseline_stop=baseline['stationary_after_staging_s'],
                         new_stop=new['stationary_after_staging_s'])
            pairs.append(p)
    save(root/'summary.json',dict(records=records,pairs=pairs))
    return records,pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--port',type=int,default=41000)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--baseline-policy-dir',type=Path,default=HERE/'baselines/l2_legacy',
                        help='Frozen previous L2 policy used to initialize a new result directory')
    parser.add_argument('--policy-dir',type=Path,default=HERE,
                        help='Candidate source to freeze when this revision does not exist yet')
    parser.add_argument('--split',choices=['development','validation'],default='development')
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--conditions',nargs='+',default=['C0','C1'])
    parser.add_argument('--baseline-only',action='store_true')
    parser.add_argument('--bev-cases',nargs='+',help='Capture actual BEV in candidate C0 cells; optional plan defaults')
    args=parser.parse_args()
    import carla
    client=carla.Client('127.0.0.1',args.port);client.set_timeout(80)
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    revisions=['baseline'] if args.baseline_only else ['baseline',args.revision]
    for revision in revisions:
        snapshot(args.baseline_policy_dir if revision=='baseline' else args.policy_dir,root/'policies'/revision)
    development, validation = case_splits(root)
    plan_path = root/'evaluation_plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    bev_cases = args.bev_cases if args.bev_cases is not None else plan.get('bev_cases',[])
    cases=args.cases or (development if args.split=='development' else validation)
    for case in cases:
        for condition in args.conditions:
            for revision in revisions:
                folder=root/case/condition/revision
                if (folder/'measurement.json').exists():
                    continue
                if folder.exists():
                    raise RuntimeError('Unfinished cell needs diagnosis before retry: '+str(folder))
                folder.parent.mkdir(parents=True,exist_ok=True)
                world=client.get_world()
                if not world.get_settings().synchronous_mode:
                    world.wait_for_tick(5.)
                if any(a.type_id.startswith(('vehicle.','walker.','sensor.')) for a in world.get_actors()):
                    raise RuntimeError('Owned evaluation left actors; inspect '+str(folder))
                world=client.load_world('Town05')
                state=dict(case=case,condition=condition,revision=revision,status='RUNNING',started=time.time())
                save(root/'state.json',state)
                command=['bash',str(ROOT/'scripts/with_legacy_paths.sh'),sys.executable,str(HERE/'run_cell.py'),
                    '--l2-field','--no-field-window','--case',case,'--condition',condition,
                    '--port',str(args.port),'--policy-dir',str(root/'policies'/revision),'--out',str(folder)]
                command.append('--legacy-field-planner' if revision=='baseline' else '--field-planner')
                if case.startswith('R3A'):command.append('--adaptive-bypass')
                environment=dict(os.environ,FAST_EVAL='1',CUDA_LAUNCH_BLOCKING='0',OMP_NUM_THREADS='4',
                                 MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
                if revision!='baseline' and condition=='C0' and case in bev_cases:
                    command.append('--show-bev')
                    environment['V2X_BEV_CAPTURE_DIR']=str(folder/'bev_capture')
                with folder.with_suffix('.log').open('x') as log:
                    process=subprocess.Popen(command,cwd=str(ROOT),env=environment,stdout=log,stderr=subprocess.STDOUT,
                                             start_new_session=True)
                    try:code=process.wait(timeout=2700)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=30)
                        save(root/'state.json',dict(state,status='WALL_TIMEOUT'))
                        raise RuntimeError('Cell timed out; retain evidence for diagnosis')
                try:
                    report=measure(folder,world.get_map())
                except Exception:
                    report=dict(case=case,condition=condition,evidence_ok=False,task_complete=False,
                                safe=False,error=traceback.format_exc())
                report.update(revision=revision,split=args.split,returncode=code)
                save(folder/'measurement.json',report)
                aggregate(root)
                save(root/'state.json',dict(state,status='FINISHED',returncode=code))
                print(json.dumps({k:report.get(k) for k in ('case','condition','revision','native_status','task_complete',
                    'route_pct','field_selected','game_s','stationary_after_staging_s')}),flush=True)
                if revision!='baseline' and (not report['evidence_ok'] or not report['safe']):
                    raise RuntimeError('Candidate evidence or physical safety failed: '+str(folder))
                if revision!='baseline':
                    # Check every newly completed cell, rather than discovering
                    # a protocol violation only after the whole split finished.
                    from field_analysis import diagnose
                    diagnostic=diagnose(folder)
                    save(diagnostic_file(folder,revision),diagnostic)
                    gates=('selected_geometry_matched','accepted_native_safe','protected_native_protocol',
                           'stationary_corridor_evidence','stationary_corridor_confirmation',
                           'continuation_confirmation','continuation_native_safety',
                           'continuation_exact_fused_forecasts','continuation_display_field','continuation_clock')
                    failed=[key for key in gates if not diagnostic.get(key,False)]
                    if any(diagnostic['infractions'].get(key,0) for key in
                           ('red_light','stop_infraction','route_dev','outside_route_lanes')):
                        failed.append('traffic_and_route_rules')
                    if failed:
                        raise RuntimeError('Candidate per-cell audit failed '+str(failed)+': '+str(folder))
                    prior=json.loads((folder.parent/'baseline/measurement.json').read_text())
                    if prior['task_complete'] and not report['task_complete']:
                        raise RuntimeError('Candidate task regressed; diagnose before expanding: '+str(folder))
                stop=root/'stop_after_current.json'
                if stop.exists() and json.loads(stop.read_text()).get('revision')==args.revision:
                    save(root/'state.json',dict(state,status='STOPPED_FOR_DIAGNOSIS'))
                    raise SystemExit(4)
    save(root/'state.json',dict(status='BATCH_FINISHED',revision=args.revision,split=args.split))


if __name__=='__main__':
    main()
