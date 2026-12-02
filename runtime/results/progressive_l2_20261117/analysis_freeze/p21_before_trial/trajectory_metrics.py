"""Read-only actual-trajectory statistics for matched original-CARLA trials.

Only scene ego states and frame-aligned returned controls are measured. No
CARLA import, network connection, planner target speed or future path is used.
A running/failed/safe-hold case may have a single-arm record but cannot enter
full-route paired summaries. Inputs are hashed from the bytes actually read.
"""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DT = .05
MOVING_SPEED = .5
MIN_CURVATURE_DISTANCE = .02
ENDPOINT_TOLERANCE = 1.
SCHEMA = 'ACTUAL_TRAJECTORY_PAIRED_METRICS_V1'
SCOPE = ('实际轨迹指标来自双方scene的50ms自车状态，区间统一为首次staging=False至最后记录，'
         '各自保留完整通行和等待。路径使用actor参考点XY；驾驶速度、加减速使用实测vx/vy，'
         '不使用规划器命令速度。曲率和车身转向率仅统计双端水平车速至少0.5m/s、'
         '移动至少0.02m的区间。steer表示实际下发控制指令，不能解释为实测轮胎角。'
         '不输出jerk；不预设轨迹更短或更平滑。仅双方审核通过且安全完整通行的同场景配对进入汇总；'
         '规定安全等待和未完成条件保留记录但不进入完整通行比较。')
DEFINITIONS = dict(
    interval='First scene row with staging=False through final scene row; all following rows must remain released.',
    duration='Last recorded world timestamp minus first released timestamp; differs from native game_s that includes startup.',
    path_length='Sum of Euclidean XY displacements of ego.transform (actor reference point), every 0.05 s.',
    planar_speed='hypot(ego.vx, ego.vy), actual snapshot horizontal velocity; scene.speed also retained separately as 3-D speed.',
    tangential_acceleration='Finite difference of actual planar speed over each consecutive 0.05 s interval, without smoothing.',
    lateral_acceleration='World finite difference of actual (vx,vy), projected onto midpoint body-right direction from ego.transform.yaw.',
    motion_curvature='Wrapped change of actual velocity heading atan2(vy,vx), divided by actual XY displacement; moving intervals only.',
    body_yaw_rate='Wrapped body yaw change divided by dt; same moving-interval filter as curvature.',
    statistical_weights='Acceleration RMS uses interval time; curvature mean/RMS use interval distance. p95_abs is the empirical 95th percentile of retained samples, not a distance-weighted percentile.',
    steering='First ego returned_controls[0].steer, matched by exact scene frame, including held controls; normalized command, not wheel angle.',
    curvature_filter=dict(both_endpoint_planar_speed_at_least_mps=MOVING_SPEED,interval_distance_at_least_m=MIN_CURVATURE_DISTANCE),
    source_comparison='Actual site/navigation route SHA-256 and model-load weight hashes must match.',
    path_endpoint_comparison=dict(start_tolerance_m=.1,end_tolerance_m=ENDPOINT_TOLERANCE,
        reason='Full-route completion permits some final-position variation; length comparisons also disclose endpoint mismatch.'),
    jerk='Omitted: no independently established velocity/pose noise model; second differentiation at 50ms would amplify quantization and actuation transients.')


def require(value, message):
    if not value:
        raise ValueError(message)


def snapshot(path, json_lines=False, optional=False):
    path=Path(path)
    if not path.exists():
        if optional:return None,None
        raise ValueError('Missing evidence: '+str(path))
    content=path.read_bytes()
    identity=dict(path=str(path.resolve()),sha256=hashlib.sha256(content).hexdigest(),bytes=len(content))
    if not json_lines:return json.loads(content.decode('utf-8')),identity
    lines=content.decode('utf-8').splitlines();result=[];partial=False
    for index,line in enumerate(lines):
        if not line.strip():continue
        try:result.append(json.loads(line))
        except ValueError:
            if index!=len(lines)-1:raise
            partial=True
    identity['partial_last_line']=partial
    return result,identity


def stats(values, weights=None):
    values=np.asarray(values,dtype=float)
    if not len(values):return dict(count=0,min=None,max=None,mean=None,rms=None,mean_abs=None,p95_abs=None)
    require(np.isfinite(values).all(),'Nonfinite metric values')
    w=np.ones(len(values)) if weights is None else np.asarray(weights,dtype=float)
    require(w.shape==values.shape and np.isfinite(w).all() and np.min(w)>0.,'Invalid metric weights')
    return dict(count=len(values),min=float(np.min(values)),max=float(np.max(values)),
        mean=float(np.average(values,weights=w)),rms=float(np.sqrt(np.average(values**2,weights=w))),
        mean_abs=float(np.average(np.abs(values),weights=w)),p95_abs=float(np.percentile(np.abs(values),95.)))


def actual_metrics(scene, controls=None):
    """Pure analysis over already read rows, also used by analytic self-tests."""
    require(scene,'Empty scene stream')
    first=next((i for i,r in enumerate(scene) if r['staging'] is False),None)
    require(first is not None,'No released scene interval')
    released=scene[first:]
    require(len(released)>=2,'Need two released ego samples')
    require(all(r['staging'] is False for r in released),'Staging restarted after release')
    frames=np.asarray([r['frame'] for r in released],dtype=np.int64)
    t=np.asarray([r['t'] for r in released],dtype=float)
    dt=np.diff(t)
    require(np.all(np.diff(frames)==1),'Nonconsecutive or duplicate scene frames')
    require(np.isfinite(t).all() and np.max(np.abs(dt-DT))<1e-6,'Scene is not consecutive 50ms snapshots')
    xy=np.asarray([[r['ego']['transform']['x'],r['ego']['transform']['y']] for r in released],dtype=float)
    yaw=np.radians([r['ego']['transform']['yaw'] for r in released])
    velocity=np.asarray([[r['ego']['vx'],r['ego']['vy']] for r in released],dtype=float)
    scene_speed=np.asarray([r['ego']['speed'] for r in released],dtype=float)
    require(np.isfinite(xy).all() and np.isfinite(yaw).all() and np.isfinite(velocity).all()
            and np.isfinite(scene_speed).all() and np.min(scene_speed)>=0.,'Invalid actual ego state')
    speed=np.linalg.norm(velocity,axis=1)
    distance=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    length=float(distance.sum());duration=float(t[-1]-t[0])
    speed_mid=.5*(speed[:-1]+speed[1:])
    integrated_speed=float(np.sum(speed_mid*dt))
    acceleration=np.diff(speed)/dt
    dv=np.diff(velocity,axis=0)/dt[:,None]
    yaw_delta=np.arctan2(np.sin(np.diff(yaw)),np.cos(np.diff(yaw)))
    yaw_mid=yaw[:-1]+.5*yaw_delta
    right=np.column_stack((-np.sin(yaw_mid),np.cos(yaw_mid)))
    lateral=np.sum(dv*right,axis=1)
    moving=(np.minimum(speed[:-1],speed[1:])>=MOVING_SPEED)&(distance>=MIN_CURVATURE_DISTANCE)
    velocity_yaw=np.arctan2(velocity[:,1],velocity[:,0])
    direction_delta=np.arctan2(np.sin(np.diff(velocity_yaw)),np.cos(np.diff(velocity_yaw)))
    curvature=direction_delta[moving]/distance[moving]
    curvature_stats=stats(curvature,weights=distance[moving])
    yaw_rate=np.degrees(yaw_delta[moving]/dt[moving])
    steering=None;control_quality=dict(available=controls is not None,matched_frames=0,missing_frames=[])
    if controls is not None:
        by_frame={r['frame']:r for r in controls}
        require(len(by_frame)==len(controls),'Duplicate applied-control frames')
        missing=[int(f) for f in frames if int(f) not in by_frame]
        control_quality['missing_frames']=missing
        control_quality['matched_frames']=len(frames)-len(missing)
        if not missing:
            selected=[]
            for frame in frames:
                row=by_frame[int(frame)]
                require(row['provider'] in ('METHOD','HELD_PREVIOUS'),'Released row has non-method control authority')
                require(len(row['returned_controls'])==1,'Expected the single ego actual returned control')
                value=float(row['returned_controls'][0]['steer'])
                require(math.isfinite(value) and -1.<=value<=1.,'Invalid actual returned steer')
                selected.append(value)
            steer=np.asarray(selected);change=np.diff(steer);rate=change/dt
            steering=dict(normalized_command=stats(steer),change_per_tick=stats(change),rate_per_s=stats(rate,dt),
                total_variation=float(np.sum(np.abs(change))),
                total_variation_per_path_m=float(np.sum(np.abs(change))/length) if length>0. else None,
                actual_tire_angle_measured=False)
    return dict(interval=dict(first_frame=int(frames[0]),last_frame=int(frames[-1]),
            first_world_t=float(t[0]),last_world_t=float(t[-1]),released_rows=len(released),
            excluded_staging_rows=first,duration_s=duration),
        path_length_m=length,start_xy=xy[0].tolist(),end_xy=xy[-1].tolist(),
        planar_speed_mps=dict(stats(speed),time_mean=integrated_speed/duration,
            moving_time_mean=float(np.average(speed_mid[moving],weights=dt[moving])) if np.any(moving) else None),
        snapshot_3d_speed_mps=stats(scene_speed),
        tangential_acceleration_mps2=dict(stats(acceleration,dt),
            maximum_acceleration=float(max(0.,np.max(acceleration))),
            maximum_braking=float(max(0.,-np.min(acceleration))),
            p95_acceleration=float(np.percentile(acceleration[acceleration>0.],95.)) if np.any(acceleration>0.) else None,
            p95_braking=float(np.percentile(-acceleration[acceleration<0.],95.)) if np.any(acceleration<0.) else None),
        lateral_acceleration_mps2=stats(lateral,dt),
        moving_motion_curvature_inv_m=dict(curvature_stats,
            moving_intervals=int(moving.sum()),excluded_low_speed_or_short_intervals=int((~moving).sum()),
            measured_path_support_m=float(distance[moving].sum()),
            heading_total_variation_rad=float(np.sum(np.abs(direction_delta[moving])))),
        moving_body_yaw_rate_deg_s=dict(stats(yaw_rate,dt[moving]),
            body_heading_total_variation_deg=float(np.sum(np.abs(np.degrees(yaw_delta[moving]))))),
        applied_steering=steering,control_quality=control_quality,
        jerk=None,jerk_omitted_reason=DEFINITIONS['jerk'],
        diagnostics=dict(path_from_actual_velocity_integral_m=integrated_speed,
            path_position_velocity_difference_m=length-integrated_speed,
            position_velocity_consistent_within_2percent_or_0p2m=abs(length-integrated_speed)<=max(.2,.02*length),
            max_clock_error_s=float(np.max(np.abs(dt-DT))),
            max_3d_minus_planar_speed_mps=float(np.max(np.abs(scene_speed-speed)))))


def full_route(measurement):
    if measurement is None:return False
    checks=measurement.get('checks') or {}
    return (measurement.get('evidence_ok') is True and measurement.get('safe') is True
        and measurement.get('task_complete') is True and measurement.get('native_status')=='Completed'
        and float(measurement.get('route_pct',0.))>=99.99 and bool(checks)
        and all(value is True for value in checks.values())
        and not any((measurement.get('collisions') or {'unknown':1}).values())
        and measurement.get('physical_offroad')==[] and measurement.get('overlap_frames')==0)


def measure_folder(folder, condition):
    folder=Path(folder).resolve();sources={};record=dict(folder=str(folder),condition=condition,
        present=folder.is_dir(),status='MISSING',safe_full_route=False,metrics=None,sources=sources)
    if not folder.is_dir():return record
    def get(name, file, lines=False):
        value,identity=snapshot(folder/file,json_lines=lines,optional=True)
        if identity is not None:sources[name]=identity
        return value
    scene=get('scene','M2_'+condition+'_scene.jsonl',True)
    if not scene:
        record['status']='WAITING_FOR_SCENE'
        return record
    controls=get('controls','M2_'+condition+'_applied_control.jsonl',True)
    measurement=get('measurement','measurement.json')
    site=get('site','site.json');route=get('route','navigation_route.json')
    model_loads=get('model_loads','M2_'+condition+'_model_loads.jsonl',True)
    end=get('scene_end','M2_'+condition+'_scene_end.json')
    record.update(status='RECORDED_PARTIAL_OR_UNAUDITED',case=(site or {}).get('candidate_id'),
        native_status=(measurement or {}).get('native_status'),route_pct=(measurement or {}).get('route_pct'),
        prescribed_safe_hold=bool((measurement or {}).get('task_complete') and
            ((measurement or {}).get('task') or {}).get('task')=='SAFE_HOLD'),
        recorded_measurement=measurement is not None,
        identity=dict(site_sha256=sources.get('site',{}).get('sha256'),
            route_sha256=sources.get('route',{}).get('sha256'),
            model_hashes=sorted({r['sha256'] for r in model_loads or []})))
    try:
        record['metrics']=actual_metrics(scene,controls)
        consistent=record['metrics']['diagnostics']['position_velocity_consistent_within_2percent_or_0p2m']
        clean=not any(s.get('partial_last_line') for s in sources.values())
        finished=bool(end and (end.get('final_scene') or {}).get('frame')==scene[-1]['frame'])
        if measurement:
            require(measurement.get('condition')==condition and measurement.get('case')==record['case'],
                    'Measurement case/condition differs from raw files')
            for key in ('site_sha256','route_sha256','model_hashes'):
                require(measurement.get(key)==record['identity'][key],'Measurement identity differs from raw '+key)
        record['safe_full_route']=bool(full_route(measurement) and finished and clean and consistent)
        record['data_quality']=dict(complete_scene_end=finished,clean_jsonl_snapshot=clean,
            position_velocity_consistent=consistent,actual_controls_complete=bool(controls)
                and not record['metrics']['control_quality']['missing_frames'])
        if record['safe_full_route']:record['status']='AUDITED_SAFE_FULL_ROUTE'
        elif measurement:record['status']='RECORDED_NOT_ELIGIBLE_FULL_ROUTE'
    except (ValueError,KeyError,TypeError,IndexError) as error:
        record.update(status='ANALYSIS_ERROR',safe_full_route=False,error=str(error))
    return record


SELECTED_METRICS = dict(path_length_m=('path_length_m',),
    post_staging_duration_s=('interval','duration_s'),
    actual_planar_mean_speed_mps=('planar_speed_mps','time_mean'),
    actual_planar_peak_speed_mps=('planar_speed_mps','max'),
    tangential_acceleration_rms_mps2=('tangential_acceleration_mps2','rms'),
    maximum_acceleration_mps2=('tangential_acceleration_mps2','maximum_acceleration'),
    maximum_braking_mps2=('tangential_acceleration_mps2','maximum_braking'),
    lateral_acceleration_rms_mps2=('lateral_acceleration_mps2','rms'),
    lateral_acceleration_p95_abs_mps2=('lateral_acceleration_mps2','p95_abs'),
    moving_path_curvature_rms_inv_m=('moving_motion_curvature_inv_m','rms'),
    moving_path_curvature_p95_abs_inv_m=('moving_motion_curvature_inv_m','p95_abs'),
    moving_body_yaw_rate_rms_deg_s=('moving_body_yaw_rate_deg_s','rms'),
    steering_command_total_variation=('applied_steering','total_variation'),
    steering_command_total_variation_per_m=('applied_steering','total_variation_per_path_m'),
    steering_command_rate_rms_per_s=('applied_steering','rate_per_s','rms'))


def value_at(record, keys):
    value=record
    for key in keys:
        if value is None:return None
        value=value[key]
    return value


def pair_metrics(baseline_folder,candidate_folder,condition):
    baseline=measure_folder(baseline_folder,condition);candidate=measure_folder(candidate_folder,condition)
    a,b=baseline.get('identity'),candidate.get('identity')
    matched=bool(a and b and a['site_sha256'] and a['route_sha256'] and a['model_hashes'] and a==b)
    paired=bool(matched and baseline['safe_full_route'] and candidate['safe_full_route'])
    result=dict(condition=condition,baseline=baseline,candidate=candidate,identity_matched=matched,
        paired_safe_full_route=paired,path_length_comparable=False,deltas=None,
        no_trajectory_quality_improvement_claim_inferred=True)
    if paired:
        old,new=baseline['metrics'],candidate['metrics']
        start=float(np.linalg.norm(np.subtract(old['start_xy'],new['start_xy'])))
        end=float(np.linalg.norm(np.subtract(old['end_xy'],new['end_xy'])))
        result['endpoints']=dict(start_distance_m=start,end_distance_m=end,
            start_tolerance_m=.1,end_tolerance_m=ENDPOINT_TOLERANCE)
        result['path_length_comparable']=start<=.1 and end<=ENDPOINT_TOLERANCE
        deltas={}
        for name,path in SELECTED_METRICS.items():
            x,y=value_at(old,path),value_at(new,path)
            deltas[name]=dict(baseline=x,candidate=y,delta=None if x is None or y is None else y-x,
                change_percent=None if x is None or y is None or abs(x)<1e-12 else 100.*(y/x-1.),
                eligible_for_comparison=result['path_length_comparable'] if name=='path_length_m' else x is not None and y is not None)
        result['deltas']=deltas
    return result


def build_campaign(root=HERE,revision='p8'):
    root=Path(root).resolve()
    require(isinstance(revision,str) and re.fullmatch(r'[A-Za-z0-9_-]+',revision),'Invalid revision')
    plan,plan_identity=snapshot(root/'plan.json')
    runtime=root.parents[1]
    require(plan.get('baseline')=='r19','This analysis requires declared r19 baseline')
    declared=[(case,condition,split) for split in ('development','regressions') for case,condition in plan[split]]
    require(len({(c,k) for c,k,_ in declared})==len(declared),'Duplicate declared conditions')
    pairs=[]
    for case,condition,split in declared:
        old=runtime/'results/field_planning_20261113_r19'/case/condition/'r19'
        new=root/'trials'/revision/case/condition/'run'
        result=pair_metrics(old,new,condition)
        result.update(case=case,split=split)
        pairs.append(result)
    eligible=[p for p in pairs if p['paired_safe_full_route']]
    endpoints=[p for p in eligible if p['path_length_comparable']]
    summary=dict(declared_conditions=len(pairs),paired_safe_full_route_conditions=len(eligible),
        endpoint_matched_path_length_conditions=len(endpoints),
        unpaired_conditions=[dict(case=p['case'],condition=p['condition'],baseline_status=p['baseline']['status'],candidate_status=p['candidate']['status']) for p in pairs if not p['paired_safe_full_route']],
        path_length_sum_m={arm:sum(p[arm]['metrics']['path_length_m'] for p in endpoints) if endpoints else None for arm in ('baseline','candidate')},
        post_staging_duration_sum_s={arm:sum(p[arm]['metrics']['interval']['duration_s'] for p in eligible) if eligible else None for arm in ('baseline','candidate')},
        notes=['All single-condition records retained; SAFE_HOLD and incomplete routes do not enter route-quality averages.',
               'Path sums include only pairs with start <=0.1m and end <=1m differences. Endpoints and per-condition metrics remain visible.',
               'Acceleration and curvature are unsmoothed snapshot differences with the stated moving filter; no jerk or smoother-trajectory conclusion is inferred.'])
    for key,path,exposure_path in (
            ('pooled_tangential_acceleration_rms_mps2',('tangential_acceleration_mps2','rms'),('interval','duration_s')),
            ('pooled_lateral_acceleration_rms_mps2',('lateral_acceleration_mps2','rms'),('interval','duration_s')),
            ('pooled_moving_path_curvature_rms_inv_m',('moving_motion_curvature_inv_m','rms'),('moving_motion_curvature_inv_m','measured_path_support_m'))):
        summary[key]={}
        for arm in ('baseline','candidate'):
            used=[p[arm]['metrics'] for p in eligible if value_at(p[arm]['metrics'],path) is not None and value_at(p[arm]['metrics'],exposure_path)>0.]
            exposure=sum(value_at(m,exposure_path) for m in used)
            summary[key][arm]=math.sqrt(sum(value_at(m,path)**2*value_at(m,exposure_path) for m in used)/exposure) if exposure else None
    return dict(schema=SCHEMA,status='PAIRED_FULL_ROUTE_METRICS_AVAILABLE' if eligible else 'NO_PAIRED_FULL_ROUTES_YET',
        revision=revision,scope=SCOPE,definitions=DEFINITIONS,sources=dict(plan=plan_identity,
            analyzer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),
        summary=summary,conditions=pairs)


def self_test():
    def scene(v=2.,curvature=.1):
        result=[]
        for i,t in enumerate(np.arange(0.,1.001,DT)):
            angle=v*curvature*t
            x=math.sin(angle)/curvature if curvature else v*t
            y=(1.-math.cos(angle))/curvature if curvature else 0.
            result.append(dict(frame=i,t=float(t),staging=False,ego=dict(transform=dict(x=x,y=y,yaw=math.degrees(angle)),
                vx=v*math.cos(angle),vy=v*math.sin(angle),speed=v)))
        return result
    circle=actual_metrics(scene())
    require(abs(circle['path_length_m']-2.)<1e-4,'Analytic circle length failed')
    require(abs(circle['moving_motion_curvature_inv_m']['mean']-.1)<1e-5,'Analytic circle curvature failed')
    require(circle['tangential_acceleration_mps2']['rms']<1e-12,'Constant speed acceleration failed')
    require(abs(circle['lateral_acceleration_mps2']['mean']-.4)<1e-5,'Analytic lateral acceleration failed')
    stopped=scene(v=0.)
    for i,row in enumerate(stopped):row['ego']['transform']['yaw']=float(i%2)*45.
    rest=actual_metrics(stopped)
    require(rest['moving_motion_curvature_inv_m']['count']==0 and rest['moving_body_yaw_rate_deg_s']['count']==0,'Stationary orientation noise was included')
    require(rest['jerk'] is None,'Unsupported jerk emitted')
    accelerating=scene(curvature=0.)
    for row in accelerating:
        t=row['t'];row['ego'].update(vx=t,vy=0.,speed=t)
        row['ego']['transform']['x']=.5*t*t
    accelerated=actual_metrics(accelerating)
    require(abs(accelerated['tangential_acceleration_mps2']['mean']-1.)<1e-12,'Actual acceleration sign/magnitude failed')
    staged=scene(curvature=0.)
    staged[0]['staging']=True;staged[1]['staging']=True
    released=actual_metrics(staged)
    require(released['interval']['first_frame']==2 and abs(released['path_length_m']-1.8)<1e-12,'Shared post-staging interval failed')
    held=[dict(frame=row['frame'],provider='METHOD' if i%4==0 else 'HELD_PREVIOUS',
        returned_controls=[dict(steer=0. if i<4 else .1)]) for i,row in enumerate(staged)]
    with_controls=actual_metrics(staged,held)
    require(abs(with_controls['applied_steering']['total_variation']-.1)<1e-12,'Actual held-steer variation failed')
    require(not full_route(dict(native_status='Failed - Agent got blocked',safe=True,task_complete=True,
        task={'task':'SAFE_HOLD'})),'Safe hold was included in full-route pairs')
    bad=scene();bad[2]['frame']+=1
    try:actual_metrics(bad)
    except ValueError:pass
    else:raise AssertionError('Missing/duplicate frame accepted')
    print('Analytic circle/acceleration, release interval, held controls, stopped-angle exclusion, jerk omission, hold exclusion and frame-gap checks passed.')


def save_report(output,result):
    output=Path(output)
    temporary=output.with_suffix(output.suffix+'.tmp')
    temporary.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    temporary.replace(output)


def completed_condition_reports(root=HERE,revision='p8'):
    """Write versioned independent per-condition analyses after comparison.

    comparison.json is only a completion marker. A failed comparison is kept
    as a failed single-condition analysis and never promotes a route outcome.
    Native measurement/receipt/source files are read, never updated.
    """
    root=Path(root).resolve()
    report=build_campaign(root,revision)
    analyzer=report['sources']['analyzer']['sha256']
    written=[]
    for condition in report['conditions']:
        trial=root/'trials'/revision/condition['case']/condition['condition']
        comparison=trial/'comparison.json'
        if not comparison.is_file():continue
        value,identity=snapshot(comparison)
        checks=value.get('checks') or {}
        output=root/'trajectory_quality'/revision/condition['case']/condition['condition']/('actual_'+analyzer[:12]+'.json')
        output.parent.mkdir(parents=True,exist_ok=True)
        artifact=dict(schema=SCHEMA,revision=revision,scope=SCOPE,definitions=DEFINITIONS,
            sources=dict(analyzer=report['sources']['analyzer'],plan=report['sources']['plan'],comparison=identity),
            comparison_checks=checks,comparison_all_checks_pass=bool(checks) and all(v is True for v in checks.values()),
            condition=condition)
        # Each analyzer version creates its own immutable derived artifact.
        if not output.exists():
            with output.open('x') as file:
                file.write(json.dumps(artifact,indent=2,ensure_ascii=False,allow_nan=False))
        written.append(str(output))
    report['completed_condition_quality_reports']=written
    return report


def watch(root,revision,output,poll_s=15.,maximum_wall_s=21600.):
    """Bounded current-experiment watcher, not a simulator or scheduler."""
    root=Path(root).resolve();started=time.monotonic();last=None
    while True:
        signature=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size)
            for p in sorted((root/'trials'/revision).glob('*/C?/comparison.json')))
        if signature!=last:
            try:
                report=completed_condition_reports(root,revision)
                save_report(output,report)
            except (ValueError,OSError,KeyError,TypeError) as error:
                # A large native receipt may have just appeared and still be
                # writing. Retain the last good independent analysis and retry;
                # never edit evidence, invent a pass, or lose the watcher.
                print('Analysis not yet readable; retaining prior report: '+str(error),flush=True)
            else:
                print(json.dumps(dict(revision=revision,completed=len(signature),
                    paired=report['summary']['paired_safe_full_route_conditions'],
                    quality_reports=report['completed_condition_quality_reports']),ensure_ascii=False),flush=True)
                last=signature
                if len(signature)==report['summary']['declared_conditions']:return
        progress,_=snapshot(root/'progress.json',optional=True)
        if progress and (progress.get('revision')!=revision or
                str(progress.get('status','')).startswith(('STOPPED','REJECTED','FAILED'))):
            print('Experiment stopped or changed revision; independent metrics watcher exiting.',flush=True)
            return
        if time.monotonic()-started>=maximum_wall_s:
            print('Metrics watcher bounded wall-time reached; native experiment is untouched.',flush=True)
            return
        time.sleep(poll_s)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE);parser.add_argument('--revision',default='p8')
    parser.add_argument('--output',type=Path);parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--watch',action='store_true',help='Recompute only when this revision receives a completed comparison; never controls simulation')
    args=parser.parse_args()
    if args.self_test:self_test();return
    output=args.output or args.root/('trajectory_metrics_'+args.revision+'.json')
    if args.watch:
        watch(args.root,args.revision,output)
        return
    result=completed_condition_reports(args.root,args.revision)
    save_report(output,result)
    print(json.dumps(dict(status=result['status'],revision=result['revision'],summary=result['summary'],output=str(output.resolve())),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
