"""Independent audit of the new actual-command native telemetry contract.

The inner inference audit is a shadow for this method.  This audit joins the
actual all-return stream to the same native-frame HUD, replays V4 qualification
separately from executed L2 banks, and regenerates referenced banks in a clean
process using only authenticated per-trial sources.  It does not award scene
success or prove perception/vehicle dynamics correct.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

CONTRACT='independent_actual_native_joint_control_audit_v1'
RUNTIME_CONTRACT='frozen_actual_joint_control_native_runtime_manifest_v1'
TICK_CONTRACT='same_frame_all_return_native_actual_command_tick_bridge_v1'
CHECKS=('kinematic','contact','road','roi','fixed_route')
CHANNELS=('steer','throttle','brake')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def records(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def require(ok,reason):
    if not ok:raise ValueError(reason)


def valid_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def control(value):
    require(isinstance(value,dict) and all(k in value for k in CHANNELS),'missing actual control channels')
    out={k:value[k] for k in CHANNELS}
    require(all(type(v) in (int,float) and math.isfinite(v) for v in out.values()),'nonfinite actual control')
    require(-1.<=out['steer']<=1. and 0.<=out['throttle']<=1. and 0.<=out['brake']<=1.,'actual control out of range')
    require(not(out['throttle']>0. and out['brake']>0.),'simultaneous actual throttle and brake')
    return out


def _expected(trial,value):
    if value is None:
        protocol=load(trial.parents[2]/'campaign_protocol.json')
        require(protocol.get('protocol')=='COMMON_METHOD_NATIVE21_V1','independent native21 protocol missing')
        value=protocol.get('runtime_source_manifest_sha256')
    require(valid_hash(value),'independent expected runtime source manifest hash missing')
    return value


def verify_sources(trial,expected):
    manifest=load(trial/'kinodynamic_manifest.json')
    require(manifest.get('contract')==RUNTIME_CONTRACT,'unsupported native runtime contract')
    require(manifest.get('source_manifest_sha256')==expected,'runtime differs from independently expected method')
    frozen=trial/'kinodynamic_runtime/source_manifest.json'
    require(frozen.is_file() and sha(frozen)==expected,'authenticated frozen source manifest bytes missing or changed')
    declared=load(frozen)['files']
    require(isinstance(declared,dict) and declared,'empty frozen runtime source manifest')
    actual={str(p.relative_to(trial/'kinodynamic_runtime')):sha(p) for p in (trial/'kinodynamic_runtime').rglob('*.py')}
    require(actual==declared,'runtime Python source set differs from independently frozen method')
    files=manifest.get('source_hashes')
    require(isinstance(files,dict) and files,'complete current runtime source mapping missing')
    for name,expected_file in files.items():
        path=Path(name)
        require(not path.is_absolute() and '..' not in path.parts,'unsafe staged source path')
        target=trial/path
        require(not target.is_symlink() and trial in target.resolve().parents,'staged source escaped trial')
        require(not any((trial/Path(*path.parts[:i+1])).is_symlink() for i in range(len(path.parts))),'staged source symlink is unsupported')
        require(target.is_file() and sha(target)==expected_file,'staged source changed: '+name)
    require(files.get('kinodynamic_runtime/source_manifest.json')==expected,'frozen manifest not bound by actual runtime manifest')
    for name,value in declared.items():
        require(files.get('kinodynamic_runtime/'+name)==value,'frozen source omitted from current source mapping')
    require(manifest.get('monitor_mode')=='joint_convex','unsupported actual own-monitor mode')
    native=manifest['native_postprocess'];require(sha(native['path'])==native['sha256'],'actual native postprocess source changed')
    return manifest


def _switches(sequence):
    exits=[i for i in range(1,len(sequence)) if sequence[i-1][1]==2 and sequence[i][1]==0]
    brief=sum(any(level>=2 for t,level in sequence[i+1:] if t-sequence[i][0]<3.) for i in exits)
    return dict(direct_l2_l0=len(exits),reentry_l2_or_l3_within_3s=brief)


def _canonical_frames(rows):
    """A logged fail-closed supersession may replace only its exact frame."""
    result={};superseded=0;last_frame=None
    for row in rows:
        frame=row.get('frame');require(type(frame) is int and frame>=0,'missing native integer frame')
        if frame in result:
            require(row.get('supersedes_prior_same_frame_record') is True,'duplicate actual native frame')
            require(row.get('raw_time_s')==result[frame].get('raw_time_s'),'supersession changed native clock')
            superseded+=1
        else:
            require(last_frame is None or frame>last_frame,'native frames are not increasing')
            last_frame=frame
        result[frame]=row
    return list(result.values()),superseded


def validate_actual_rows(rows,hud,manifest_sha):
    errors=[];sequence=[];certified=[];overrides=0;previous=None
    byframe={}
    for h in hud:
        frame=h.get('frame')
        if frame in byframe:errors.append(dict(frame=frame,reason='duplicate same-frame HUD'))
        byframe[frame]=h
    for r in rows:
        frame=r['frame']
        try:
            require(r.get('contract')==TICK_CONTRACT,'unsupported actual native tick contract')
            require(r.get('manifest_sha256')==manifest_sha,'actual tick runtime source manifest changed')
            require(r.get('native_bridge_deployed') is True,'actual native return bridge not deployed')
            require(r.get('return_kind') in ('BOOTSTRAP','METHOD','HELD_PREVIOUS'),'unknown actual return branch')
            now=r.get('raw_time_s');require(type(now) in (int,float) and math.isfinite(now),'missing raw actual clock')
            require(previous is None or frame==previous['frame']+1,'missing actual native return frame')
            if previous is not None:
                # Named nominal/binary32 CARLA encodings, no physical tolerance.
                import struct
                d=now-previous['raw_time_s'];eps=4.*sys.float_info.epsilon*max(1.,abs(now),abs(previous['raw_time_s']))
                require(any(abs(d-v)<=eps for v in (.05,struct.unpack('<f',struct.pack('<f',.05))[0])),'actual frame clock cadence changed')
            c=control(r['actual_returned_control']);require(c==control(r['control']),'logged control differs from actual VehicleControl')
            import struct
            require(all(struct.unpack('!f',struct.pack('!f',v))[0]==v for v in c.values()),'actual VehicleControl channels are not exact binary32 values')
            h=byframe.get(frame);require(h is not None,'same native-frame HUD missing')
            require(h.get('actual_returned_control')==c,'same-frame HUD actual command differs')
            level=r.get('actual_manager_level');require(level is None or type(level) is int and level in (0,1,2,3),'invalid actual manager level')
            require(h.get('level')==level,'same-frame HUD actual manager level differs')
            require(h.get('step')==r.get('step'),'HUD decision step differs from actual native return')
            own=r.get('current_own_state');require(isinstance(own,dict) and own.get('sha256')==digest({k:v for k,v in own.items() if k!='sha256'}),'current actual own selfhash invalid')
            require(own.get('world_frame')==frame and own.get('timestamp')==now and own.get('step')==r.get('step'),'current actual own frame/time/step differs')
            if previous is not None and previous.get('command_has_clearance_certificate') is True:
                require(own.get('prior_applied_throttle')==previous['actual_returned_control']['throttle'],'measured prior own throttle differs from previously returned owned command')
            require(type(r.get('command_has_clearance_certificate')) is bool,'actual clearance flag untyped')
            certified_flag=r['command_has_clearance_certificate']
            require(h.get('actual_control_certified') is certified_flag,'HUD clearance status differs')
            require(h.get('riskfield_active') is (r.get('owned_riskfield_active') is True),'HUD actual field activity differs')
            require(r.get('fresh_perception') is (r.get('return_kind')=='METHOD'),'held/bootstrap falsely marked fresh perception')
            if level is not None:sequence.append((now,level))
            if certified_flag:
                require(level==2 and r.get('owned_riskfield_active') is True,'certified bank lacks actual selected L2 field authority')
                require(valid_hash(r.get('active_schedule_sha256')) and valid_hash(r.get('active_certificate_sha256')),'actual bank binding absent')
                require(len(r.get('own_body_world_vertices',[]))==8,'actual installed 8-vertex own body missing')
                certified.append(r)
            if r.get('details',{}).get('runtime_state_override') is not None:
                overrides+=1;require(level==3 and not certified_flag and c['throttle']==0. and c['brake']==1.,'runtime override not explicit uncertified L3 full brake')
                override=r.get('details',{}).get('runtime_state_override')
                require(isinstance(override,dict) and override.get('committed') is True,'runtime L3 override commit receipt missing')
                request=override['request'];receipt=override['receipt']
                require(receipt.get('committed') is True and receipt.get('request_sha256')==digest(request),'runtime override request/commit binding differs')
                require(request.get('frame')==frame and request.get('raw_time_s')==now and request.get('own_state_sha256')==own['sha256'],'runtime override not bound to actual current own')
                require(request.get('actual_control')==c and request.get('level')==3,'runtime override actual command differs')
            if level==3:require(not certified_flag and c['throttle']==0. and c['brake']==1.,'actual L3 not uncertified full brake')
            previous=r
        except (ValueError,KeyError,TypeError) as e:errors.append(dict(frame=frame,reason=str(e)))
    return dict(errors=errors,certified=certified,sequence=sequence,overrides=overrides,hud=byframe)


def _qualification(row,frame):
    """Restore only an independently bound original NAV request for V4 replay."""
    from audit_interaction_levels import digest as field_digest,field_matches
    row=copy.deepcopy(row);frame=copy.deepcopy(frame)
    require(field_matches(frame,row['evidence']['field_sha256']),'V4 evidence differs from original actual field frame')
    q=frame.get('requested_handoff_qualification')
    if q is None and frame.get('gate')!='handoff':return row,frame,None
    original_digest=field_digest(frame)
    h=frame.get('handoff');require(isinstance(h,dict),'qualified original NAV handoff missing')
    candidate=h.get('candidate');require(isinstance(candidate,dict),'genuine original NAV proof missing')
    if q is not None:
        require(q.get('gate')=='handoff' and q.get('field_built') is True and q.get('step')==row['step'] and q.get('raw_level')==0,'invalid NAV qualification request frame')
        require(q.get('genuine_NAV_proof_sha256')==digest(candidate) and q.get('alignment')==h.get('alignment'),'genuine NAV qualification proof/frame mismatch')
    require(h.get('step')==row['step'],'original NAV handoff belongs to another step')
    require(h.get('alignment',{}).get('ok') is True,'original NAV alignment rejected')
    gates=('contact','road','nominal_road','driving_surface','execution_prefix','route_corridor')
    require(all(candidate.get(k,{}).get('ok') is True for k in gates),'original NAV handoff lacks complete legacy hard proof')
    bounds=candidate.get('execution_bounds_road');require(isinstance(bounds,list) and len(bounds)==2 and all(v.get('ok') is True for v in bounds),'original NAV handoff lacks both execution bounds')
    nominal=h.get('nominal_execution') or candidate.get('nominal_execution')
    require(isinstance(nominal,dict) and nominal.get('execution_source')=='NAV_PP_V1_held_nominal_steer_v1','new bank cannot impersonate genuine original NAV qualification')
    prefix=candidate['execution_prefix'];own=frame.get('prefix_roi_seed',{}).get('own_state',{})
    require(prefix.get('own_state')==own and own.get('step')==row['step'],'NAV prefix is not current own frame')
    require(prefix.get('control',{}).get('kind')=='NAV_longitudinal_domain' and
        prefix.get('control',{}).get('domain')==dict(throttle=[0.,1.],brake=[0.,1.],simultaneous=False) and
        prefix.get('model',{}).get('request',{}).get('command_kind')=='NAV_longitudinal_domain','NAV controller domain missing')
    frame['gate']='handoff';row['evidence']['field_sha256']=field_digest(frame)
    return row,frame,dict(step=row['step'],restored=q is not None,original_field_sha256=original_digest,
        qualification_field_sha256=field_digest(frame),genuine_NAV_proof_sha256=digest(candidate))


def audit_levels(trial,rows,hud):
    from audit_interaction_levels import Checker,expected_dependencies
    raw=list(records(trial/'level_transitions.jsonl'));byraw={r['step']:r for r in raw}
    require(len(byraw)==len(raw),'duplicate V4 trace step')
    require(all(a['step']<b['step'] for a,b in zip(raw,raw[1:])),'V4 decision trace not increasing')
    identity=load(trial/'candidate_identity.json');expected=expected_dependencies(identity)
    require(all(sha(trial/name)==value==identity.get('staged_sha256',{}).get(name)==identity.get('policy_hashes',{}).get(name) for name,value in expected.items()),'V4 reviewed dependency identity differs')
    bystep={r['step']:r for r in rows if r.get('return_kind')=='METHOD'}
    require(len(bystep)==sum(r.get('return_kind')=='METHOD' for r in rows),'duplicate actual METHOD step')
    checker=Checker(load(trial/'navigation_route.json')['route']);restored=[];overrides=[];checked=set();handoffs=[];inputs={}
    # Full field rows can be megabytes each. Retain no unrelated candidate
    # histories; original field evidence is parsed one decision at a time.
    for original_frame in records(trial/'field_frames.jsonl'):
        step=original_frame.get('step')
        if step not in byraw:continue
        original=byraw[step];require(step not in checked,'duplicate actual field decision step');r=bystep.get(step)
        require(r is not None,'V4 trace lacks actual METHOD return');h=hud[r['frame']]
        row,frame,restoration=_qualification(original,original_frame)
        inputs[step]=dict(step=step,now=original['now'],manager_speed_mps=(original.get('evidence',{}).get('episode_input') or {}).get('speed'),
            speed_limit_mps=frame.get('speed_limit_mps'),own_state_sha256=frame.get('prefix_roi_seed',{}).get('own_state',{}).get('sha256'),
            field_tracks_sha256=digest(frame.get('tracks')),reference_sha256=digest(frame.get('reference')))
        if restoration:restored.append(restoration);handoffs.append(frame)
        if restoration and original['level']==2 and r.get('actual_manager_level')==2:
            require(r.get('command_has_clearance_certificate') is True and h.get('riskfield_active') is True,
                'held genuine NAV qualification has no actual L2 bank/HUD authority')
        # V4 is the perception decision. A later own-execution override must
        # remain real L3 in the actual audit; only its pre-override decision is
        # used here to independently replay the original V4 state machine.
        temporal=h.get('temporal_state');expected_temporal=copy.deepcopy(original)
        if r.get('details',{}).get('runtime_state_override') is not None:
            require(isinstance(temporal,dict) and temporal.get('runtime_execution_override',{}).get('frame')==r['frame'],'runtime override absent from same-frame manager/HUD state')
            normalized={k:v for k,v in temporal.items() if k!='runtime_execution_override'};normalized['level']=original['level']
            require(normalized==original,'runtime override changed original V4 decision evidence')
            overrides.append(step)
        else:require(temporal==original,'actual HUD V4 decision differs from trace')
        ctl=dict(decision=dict(level=original['level'],control_mode=original['evidence']['execution_mode']),returned_control=r['actual_returned_control'])
        replay_hud=(row['now'],row['level'],row,bool(h.get('riskfield_active') or restoration))
        checker.check(row,frame,ctl,replay_hud);checked.add(step)
    require(set(bystep)==checked==set(byraw),'actual METHOD/field/V4 trace coverage differs')
    return dict(verified=not checker.errors,count=checker.count,errors=checker.errors,restored_NAV_qualification=restored,
        runtime_override_decisions_separately_audited=overrides,releases=checker.releases,waits=checker.waits,
        _handoff_frames=handoffs,_decision_inputs=inputs)


def _run_worker(trial,bundle=None,applied=None,handoff=None,decision_input=None):
    with tempfile.TemporaryDirectory(prefix='native-bank-audit-') as tmp:
        request=Path(tmp)/'request.json';output=Path(tmp)/'output.json'
        request.write_text(json.dumps(dict(trial=str(trial),bundle=None if bundle is None else str(bundle),applied=applied,
            handoff=handoff,decision_input=decision_input),allow_nan=False))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(request),str(output)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
        require(completed.returncode==0 and output.is_file(),'staged bank replay failed: '+completed.stderr[-2500:])
        return load(output)


def audit(trial,expected_source_manifest_sha256=None,replay_banks=True):
    trial=Path(trial).resolve();out=dict(contract=CONTRACT,case=trial.parents[1].name,enabled=True,
        expected_source_manifest_sha256=expected_source_manifest_sha256,source_verified=False,
        native_joint_control_compliance='unsupported',v2_compliance='failed',hud_control_mismatches=0,
        observed=dict(direct_l2_l0=0,reentry_l2_or_l3_within_3s=0),l3_entries=0,errors=[],banks=[],
        actual_native_frames=0,certified_native_frames=0,terminal_record_present=False,
        scope='Actual native frame/HUD/control, independent V4 qualification replay and regenerated finite engineering command banks; no scene-success, perception-correctness or real-dynamics guarantee')
    try:
        result_path=trial/'result.json'
        if result_path.is_file():
            terminal=load(result_path)
            native=terminal.get('native_records')
            out.update(terminal_record_present=isinstance(native,list) and bool(native) and all(isinstance(r.get('status'),str) for r in native),
                native_terminal_status=terminal.get('native_status'),result_sha256=sha(result_path))
        expected=_expected(trial,expected_source_manifest_sha256);out['expected_source_manifest_sha256']=expected
        manifest=verify_sources(trial,expected);out['source_verified']=True
        rows,superseded=_canonical_frames(records(trial/'native_applied.jsonl'));require(rows,'actual native return stream is empty')
        actual=validate_actual_rows(rows,list(records(trial/'decision_hud.jsonl')),sha(trial/'kinodynamic_manifest.json'))
        out.update(decisions=len(rows),actual_native_frames=len(rows),superseded_fail_closed_records=superseded,
            hud_control_mismatches=len(actual['errors']),observed=_switches(actual['sequence']),
            l3_entries=sum(level==3 and(i==0 or actual['sequence'][i-1][1]!=3) for i,(_,level) in enumerate(actual['sequence'])),
            certified_native_frames=len(actual['certified']),runtime_overrides=actual['overrides'])
        out['errors'].extend(actual['errors'])
        levels=audit_levels(trial,rows,actual['hud']);handoffs=levels.pop('_handoff_frames');inputs=levels.pop('_decision_inputs');out['interaction_level_replay']=levels
        out['candidate_decisions_checked']=levels['count'];out['errors'].extend(levels['errors'])
        groups={}
        for r in actual['certified']:groups.setdefault(r['active_schedule_sha256'],[]).append(r)
        starts=[]
        for applied in groups.values():
            first=applied[0];require(first.get('return_kind')=='METHOD' and first.get('source_decision_frame')==first['frame'],
                'owned command bank did not start at a fresh actual decision frame')
            starts.append(first['frame'])
        require(not starts or all((v-min(starts))%4==0 for v in starts),'actual replacement banks left the original four-tick phase')
        require(replay_banks is True or not groups,'bank replay disabled; cannot certify actual command execution')
        for schedule,applied in groups.items():
            path=trial/'kinodynamic_banks'/(schedule+'.json');require(path.is_file(),'referenced actual bank bundle missing')
            replay=_run_worker(trial,path,applied,decision_input=inputs[applied[0]['step']]);out['banks'].append(replay)
            require(replay.get('verified') is True,'regenerated actual bank/monitor rejected: '+schedule)
        out['genuine_NAV_replays']=[]
        for frame in handoffs:
            require(replay_banks is True,'genuine NAV physical replay disabled')
            replay=_run_worker(trial,handoff=frame,decision_input=inputs[frame['step']]);out['genuine_NAV_replays'].append(replay)
            require(replay.get('verified') is True,'genuine original NAV hard-chain replay failed')
        out['v2_policy_hash_verified']=True
        out['native_joint_control_compliance']='verified' if not out['errors'] and levels['verified'] else 'failed'
        out['v2_compliance']=out['native_joint_control_compliance']
    except (ValueError,KeyError,TypeError,OSError,json.JSONDecodeError) as e:
        out['errors'].append(dict(reason=str(e)))
        out['native_joint_control_compliance']='failed' if out['source_verified'] else 'unsupported'
    return out


def _worker_handoff(trial,frame,decision_input):
    """Re-run the original NAV geometric/domain hard chain, never a new bank."""
    from types import SimpleNamespace as NS
    import numpy as np
    import carla
    import execution_verifier
    from l2_field import lattice,risk_planner,execution_prefix,prefix_contact
    from l2_field.field import OccupancyField
    from l2_field.route_corridor import RouteCorridor
    from l2_field.connector_association import ConnectorAssociation
    import team_code.trustrisk.multilevel_decision as module
    import time
    started=time.monotonic();h=frame['handoff'];old=h['candidate'];nominal=h['nominal_execution']
    capture=frame['prefix_roi_seed'];own=capture['own_state'];geometry=capture['geometry'];pd=own['actor_transform']
    require(decision_input['step']==frame['step']==own['step'] and decision_input['now']==own['timestamp'] and
        decision_input['own_state_sha256']==own['sha256'] and decision_input['field_tracks_sha256']==digest(frame['tracks']) and
        decision_input['reference_sha256']==digest(frame['reference']) and decision_input['manager_speed_mps']==nominal['raw_initial_speed_mps'],
        'genuine NAV request differs from independently audited current decision input')
    require(own.get('sha256')==digest({k:v for k,v in own.items() if k!='sha256'}),'NAV current own hash invalid')
    require(geometry.get('sha256')==digest({k:v for k,v in geometry.items() if k!='sha256'}),'NAV installed geometry hash invalid')
    pose=carla.Transform(carla.Location(**{k:pd[k] for k in ('x','y','z')}),carla.Rotation(**{k:pd[k] for k in ('yaw','pitch','roll')}))
    roadmap=carla.Map('recorded_public_map',(trial/'Town05_geometry.xodr').read_text())
    prefix=old['execution_prefix'];world_id=prefix['road']['resolver']['cache_context']['world_id']
    world=NS(id=world_id,get_map=lambda:roadmap,get_snapshot=lambda:NS(frame=own['world_frame'],timestamp=NS(elapsed_seconds=own['world_elapsed_seconds'])))
    extent=frame['physical_ego_extent'];effective=frame['ego_extent']
    actor=NS(id=own['actor_id'],type_id=geometry['actor_type'],get_transform=lambda:pose,get_world=lambda:world,
        get_control=lambda:NS(steer=nominal['nominal_steer'],throttle=own['prior_applied_throttle']),
        get_velocity=lambda:carla.Vector3D(*own['velocity_world_mps']),get_angular_velocity=lambda:carla.Vector3D(*own['angular_velocity_world_deg_s']),
        bounding_box=carla.BoundingBox(carla.Location(),carla.Vector3D(x=extent[0],y=extent[1],z=.8)))
    manager=module.MultiLevelDecisionManager({});manager._current_ego_actor=actor;manager._current_timestamp=own['timestamp']
    manager._current_ego_speed=nominal['raw_initial_speed_mps'];manager._decision_max_speed=frame['speed_limit_mps']
    manager._progressive_execution_geometry=geometry;phys=nominal['own_physics']
    manager._progressive_execution_physics=(phys['wheelbase_m'],phys['maximum_steer_angle_rad'],phys['steering_curve_kmh'])
    manager._road_validation_context=(roadmap,pose);manager._progressive_road_reference=np.asarray(frame['reference']);manager._ego_extent=lambda:extent
    manager.topology_target_direction_dot=frame['road_runtime_parameters']['topology_target_direction_dot']
    manager._nominal_steer=nominal['nominal_steer'];manager._nominal_curvature=nominal['nominal_curvature']
    manager.progressive_nominal_acceleration=nominal['nominal_acceleration_mps2'];manager.comfortable_deceleration=nominal['nominal_deceleration_mps2']
    manager.response_latency=nominal['nominal_response_latency_s'];manager._physical_predictions=[]
    native=NS(name=nominal['native_selected_name'],command_speed=nominal['native_command_speed'],
        path=NS(points=np.asarray(nominal['raw_native_geometry'])),waypoints=np.asarray(nominal['raw_native_xy']),
        execution_bounds=[np.asarray(v) for v in nominal['raw_native_bounds']],profile=NS(name='audited_native_source'))
    candidate=risk_planner.nominal_execution_candidate(manager,module,native,actor)
    require(candidate is not None and candidate.nominal_execution_proof==nominal and candidate.path.points.tolist()==old['geometry'] and
        candidate.command_speed==old['speed'] and candidate.waypoints.tolist()==old['xy'] and
        [v.tolist() for v in candidate.execution_bounds]==old['execution_bounds'],'genuine NAV profiles are not original source kinematic profiles')
    require(candidate.kinematic_proof==old['kinematic_proof'],'genuine NAV physical-profile proof differs')
    require(old['speed']==nominal['exact_native_target_speed_mps']==nominal['native_command_speed'] and nominal['horizon_s']==2.,'genuine NAV target/horizon identity changed')
    corridor=RouteCorridor((trial/'navigation_route.json').read_bytes(),(trial/'Town05_geometry.xodr').read_bytes())
    session=risk_planner.RiskSession.__new__(risk_planner.RiskSession)
    session.manager=manager;session.module=module;session.agent=NS(step=own['step']);session.frame=frame
    session._effective_extent=effective;session._route_corridor=corridor
    session._connector_association=ConnectorAssociation(corridor,load(trial/'navigation_route.json')['route'])
    field=OccupancyField(frame['tracks'],frame['dt'])
    contact=risk_planner.continuous_contact(field,candidate,manager.planner_dt,effective)
    require(contact==old['contact'] and contact.get('ok') is True,'genuine NAV contact certificate differs under current field')
    road,bounds,nominal_road,details=risk_planner.road_certificate(manager,module,candidate,actor,effective,session._connector_association)
    require(road.get('ok') is True and nominal_road.get('ok') is True and all(v.get('ok') is True for v in bounds),'genuine NAV original road gates reject')
    surface=risk_planner.driving_surface_certificate(manager,candidate,actor,effective)
    require(surface.get('ok') is True,'genuine NAV physical body Driving surface rejects')
    regenerated=session.prefix_certificate(field,candidate,actor,session.prepared_control(candidate))
    require(regenerated.get('ok') is True and regenerated['model']==prefix['model'] and regenerated['control']==prefix['control'],'genuine NAV domain prefix does not regenerate')
    require(regenerated.get('contact')==prefix.get('contact') and regenerated.get('roi_support')==prefix.get('roi_support'),'genuine NAV prefix current-field contact/ROI differs')
    fixed=corridor.certify(manager,actor,surface,regenerated)
    require(fixed.get('ok') is True,'genuine NAV fixed public route rejects')
    # Operational cache history is not clearance evidence. All original
    # geometry/query/hull/source/extent/threshold fields remain compared.
    bookkeeping={'actual_raw_map_queries','resolver_calls','query_cache_hits','body_cache_hits','body_cache_hit','hull_cache_hits'}
    def physical(value):
        if isinstance(value,dict):return {k:physical(v) for k,v in value.items() if k not in bookkeeping}
        if isinstance(value,list):return [physical(v) for v in value]
        return value
    for name,new,previous in (('road',road,old['road']),('bounds',bounds,old['execution_bounds_road']),
        ('nominal_road',nominal_road,old['nominal_road']),('driving_surface',surface,old['driving_surface']),
        ('execution_prefix',regenerated,prefix),('route_corridor',fixed,old['route_corridor'])):
        require(physical(new)==physical(previous),'genuine NAV physical proof differs beyond cache counters: '+name)
    return dict(verified=True,step=frame['step'],genuine_NAV_proof_sha256=digest(old),current_field_sha256=digest(frame['tracks']),
        gates_recomputed=['original_kinematic_profiles','continuous_contact','road','nominal_road','execution_bounds_road',
            'physical_and_tracking_Driving_surface','NAV_full_longitudinal_domain_prefix','prefix_contact','prefix_ROI','fixed_public_route'],
        no_actual_L2_bank_used_as_NAV_proof=True,ignored_cache_bookkeeping=sorted(bookkeeping),wall_seconds=time.monotonic()-started)


def worker(request,output):
    """Fresh process: no live actors, simulator connection or mutable policy."""
    import time
    from types import SimpleNamespace as NS
    data=load(request);trial=Path(data['trial']).resolve();bundle=load(data['bundle']) if data.get('bundle') else None;runtime=trial/'kinodynamic_runtime'
    root=next(p for p in trial.parents if (p/'simulation').is_dir())
    sys.path[:0]=[str(trial),str(runtime),*(str(runtime/p) for p in ('kinodynamic_search','kinodynamic_schedule','command_tube_stop','planner_structure')),
        str(root/'simulation/leaderboard'),str(root/'simulation/scenario_runner'),str(root/'experiments/risk_field_decision')]
    import numpy as np
    import carla
    import consistent_bank,execution_verifier,nominal_schedule,native_control_binding
    from fast_staged_verifier import make_staged_verifier
    from own_bank_tracking import make_public_route_check
    from kinodynamic_native.serialized_tracking import make_tracking_check
    from frame_schedule_owner import FrameScheduleOwner,CERTIFICATE_CONTRACT,RECEIPT_SCOPE,BINDINGS
    from l2_field import execution_prefix,execution_control,prefix_contact,risk_planner
    from l2_field.field import OccupancyField
    from l2_field.route_corridor import RouteCorridor
    from l2_field.connector_association import ConnectorAssociation
    from kinodynamic_native.runtime_factory import check_manifest,check_import_paths
    import team_code.trustrisk.multilevel_decision as module
    manifest=load(trial/'kinodynamic_manifest.json');check_manifest(trial,manifest);check_import_paths(trial,manifest)
    if data.get('handoff') is not None:
        result=_worker_handoff(trial,data['handoff'],data['decision_input']);check_manifest(trial,manifest);check_import_paths(trial,manifest)
        output.write_text(json.dumps(result,sort_keys=True)+'\n');return
    for p,h in bundle['source_files'].items():require(sha(p)==h,'actual proof source file changed')
    require(bundle['status']=='ACTUAL_FINAL_CONTEXT_VERIFIED_NOT_YET_RETURNED','prepared-only bank has no actual final authority')
    own=bundle['capture']['own_state'];geometry=bundle['capture']['geometry'];prefix=bundle['wire_prefix'];ep=bundle['epoch_field']
    params=bundle['envelope_metadata']['assumptions'];started=time.monotonic()
    envelope=consistent_bank.build_schedule(prefix['model'],bundle['all10_wire_commands'],
        brake_deceleration_lower=params['brake_deceleration_lower_mps2'],brake_latency=params['brake_latency_s'])
    require({k:v for k,v in envelope.items() if k!='model'}==bundle['envelope_metadata'],'actual envelope metadata does not regenerate')
    require(envelope['sha256']==bundle['schedule_sha256'] and envelope['identity']==bundle['model_identity'] and envelope['identity']['model_sha256']==bundle['model_sha256'],'full actual model identity differs')
    require(prefix['model']==execution_prefix.generate_prefixes(prefix['model']['request']),'actual first-hold model does not regenerate')
    nominal=nominal_schedule.select_nominal_branch(prefix['model'],envelope)
    require({k:v for k,v in nominal.items() if k not in ('local_poses','rear_local_poses','rear_body_velocity_mps','yaw_rate_rad_s','times_s')}==bundle['nominal_identity'],'actual nominal branch differs')
    binding=bundle['wire_binding'];req=binding['original_request'];recipe=bundle['raw_selected_recipe']
    inp=data['decision_input']
    require(inp['step']==own['step'] and inp['now']==own['timestamp'] and inp['own_state_sha256']==own['sha256'] and
        inp['field_tracks_sha256']==digest(ep['tracks']) and inp['reference_sha256']==digest(ep['reference']),
        'bank current own/field/public-reference differs from independently audited decision frame')
    require(type(inp['speed_limit_mps']) in (int,float) and 0.<=recipe['target_speed_mps']<=inp['speed_limit_mps'],'actual target exceeds original current cap')
    expected_request=dict(version=execution_control.VERSION,step=own['step'],selected_step=own['step'],geometry=recipe['geometry'],
        ego_speed_mps=inp['manager_speed_mps'],target_speed_mps=recipe['target_speed_mps'],hold_s=execution_control.HOLD_S,
        physics=geometry['execution_physics'],limits=execution_control.DEFAULT_LIMITS,lookahead_seconds=execution_control.LOOKAHEAD_SECONDS)
    require(req==expected_request,'raw selected controller differs from independently bound current request')
    final_selected=bundle['actual_final_selected_candidate']
    require(final_selected['geometry']==recipe['geometry'] and final_selected['target_speed_mps']==recipe['target_speed_mps'],'actual final selected candidate differs from original controller recipe')
    require(req['physics']==prefix['model']['request']['physics'],'original controller/prefix installed physics mismatch')
    native_control_binding.verify_binding(binding,execution_control,manifest['native_postprocess']['path'],
        dict(controller_sha256=manifest['runtime_sources']['execution_control'],native_postprocess_sha256=manifest['native_postprocess']['sha256']),
        expected_request,dict(step=own['step'],world_frame=own['world_frame'],raw_time_s=own['timestamp']),bundle['actual_final_native_context'],False)
    provenance=bundle['wire_provenance'];slots=provenance['raw_slot_provenance'];require(len(slots)==10,'future controller/owned primitive provenance incomplete')
    for index,item in enumerate(slots):
        command=control(item['command']);request_slot=item.get('request')
        if request_slot is not None:
            require(request_slot['step']==request_slot['selected_step']==own['step'] and request_slot['physics']==req['physics'] and
                0.<=request_slot['target_speed_mps']<=recipe['target_speed_mps'] and request_slot['limits']==execution_control.DEFAULT_LIMITS,
                'future controller request changed current source/target cap/limits')
            require(execution_control.compute_control(copy.deepcopy(request_slot))==item['result'],'original future controller result differs')
            require({k:item['result'][k] for k in CHANNELS}==command,'future controller command differs')
        else:
            require(item['source'] in ('owned_constant_wait_repeat','declared_owned_fullbrake_primitive') and command['throttle']==0. and command['brake']==1.,'unproven future command')
        wire=native_control_binding.float32_command(execution_control.normalize_control(command,bundle['actual_final_native_context']))['command']
        require(wire==envelope['commands'][index],'actual future WIRE command differs')
    pose_data=own['actor_transform'];pose=carla.Transform(carla.Location(**{k:pose_data[k] for k in ('x','y','z')}),carla.Rotation(**{k:pose_data[k] for k in ('yaw','pitch','roll')}))
    roadmap=carla.Map('recorded_public_map',(trial/'Town05_geometry.xodr').read_text());oldproof=bundle['full_five_gate_proof']
    require(digest(oldproof)==bundle['full_proof_sha256'] and oldproof.get('ok') is True and all(oldproof[k].get('ok') is True for k in CHECKS),'actual complete hard proof invalid')
    world_id=oldproof['road']['resolver']['cache_context']['world_id'];extent=ep['physical_ego_extent']
    world=NS(id=world_id,get_map=lambda:roadmap,get_snapshot=lambda:NS(frame=own['world_frame'],timestamp=NS(elapsed_seconds=own['world_elapsed_seconds'])))
    actor=NS(id=own['actor_id'],type_id=geometry['actor_type'],get_transform=lambda:pose,get_world=lambda:world,
        get_control=lambda:NS(steer=prefix['model']['request']['command']['steer'],throttle=own['prior_applied_throttle']),
        get_velocity=lambda:carla.Vector3D(*own['velocity_world_mps']),get_angular_velocity=lambda:carla.Vector3D(*own['angular_velocity_world_deg_s']),
        bounding_box=carla.BoundingBox(carla.Location(),carla.Vector3D(x=extent[0],y=extent[1],z=.8)))
    manager=module.MultiLevelDecisionManager({});manager._current_ego_actor=actor;manager._current_timestamp=own['timestamp']
    manager._current_ego_speed=req['ego_speed_mps'];manager._progressive_execution_geometry=geometry
    phys=req['physics'];manager._progressive_execution_physics=(phys['wheelbase_m'],phys['maximum_steer_angle_rad'],phys['steering_curve_kmh'])
    manager._road_validation_context=(roadmap,pose);manager._progressive_road_reference=np.asarray(ep['reference']);manager._ego_extent=lambda:extent
    manager.topology_target_direction_dot=bundle['road_runtime_parameters']['topology_target_direction_dot']
    manager.emergency_deceleration=params['brake_deceleration_lower_mps2'];manager.response_latency=params['brake_latency_s']
    corridor=RouteCorridor((trial/'navigation_route.json').read_bytes(),(trial/'Town05_geometry.xodr').read_bytes())
    require(bundle['route_identity']==dict(route_sha256=corridor.context['source']['published_route_file_sha256'],map_sha256=corridor.context['source']['public_map_sha256']),'actual public route/map hash differs')
    session=NS(manager=manager,agent=NS(step=own['step']),frame=dict(roi_bounds=ep['roi_bounds']),_effective_extent=ep['effective_tracking_extent'],_route_corridor=corridor)
    field=OccupancyField(ep['tracks'],ep['dt']);execution_verifier.initialize_actual_corridor(session,actor,own,corridor)
    seed=dict(kinematic_proof=recipe['original_kinematic_proof'],execution_prefix=prefix,original_geometric_proof_is_not_clearance=True)
    checker=make_staged_verifier(execution_verifier,consistent_bank.build_schedule,accelerate=True)
    handle=checker.prepare(session,actor,own,corridor,field,envelope,seed);proof=checker.finish(handle) if handle['ok'] is True else handle['proof']
    require(proof.get('ok') is True and all(proof[k].get('ok') is True for k in CHECKS),'regenerated full physical hard proof rejected')
    # Cache hit counters are operational history, never physical evidence.
    omitted={'road':('actual_raw_map_queries','hull_cache_hits','query_cache_hits','resolver_calls'),
             'fixed_route':('query_cache_hits',)}
    def physical(value):
        v=copy.deepcopy(value)
        for gate,keys in omitted.items():
            for key in keys:v[gate].pop(key,None)
        return v
    require(physical(proof)==physical(oldproof),'regenerated physical proof differs beyond declared cache bookkeeping')
    cert=bundle['actual_final_certificate'];receipt=bundle['actual_final_verifier_receipt']
    require(cert.get('contract')==CERTIFICATE_CONTRACT and cert.get('schedule_sha256')==envelope['sha256'],'actual native authority certificate mismatch')
    require(cert.get('field_sha256')==digest(ep['tracks']) and cert.get('route_sha256')==bundle['route_identity']['route_sha256'],'actual authority field/route binding differs')
    require(receipt.get('verified') is True and receipt.get('scope')==RECEIPT_SCOPE and receipt.get('proof_sha256')==digest(oldproof) and receipt.get('certificate_sha256')==digest(cert),'actual complete verifier receipt mismatch')
    for key in BINDINGS:require(cert.get(key)==receipt.get(key),'certificate/receipt binding mismatch: '+key)
    def verified(c,e):
        require(c==cert and e==envelope,'owner replay changed independently regenerated authority')
        return receipt
    owner=FrameScheduleOwner(verified);owner.frameoffer(cert['start_frame'],cert['start_time_s'],cert['step'],envelope,cert)
    tracking=make_tracking_check(mode='joint_convex',public_road_check=make_public_route_check(corridor),public_map_sha256=bundle['route_identity']['map_sha256'])
    context=dict(envelope=envelope,certificate=cert,initial_own_state=own,full_proof=oldproof,full_verifier_receipt=receipt,
        initial_world_id=world_id,geometry_sha256=geometry['sha256'],nominal=nominal,route_identity=bundle['route_identity'])
    results=[]
    for row in data['applied']:
        require(row['active_certificate_sha256']==digest(cert),'actual frame refers to another certificate')
        state=owner.command(row['frame'],row['raw_time_s']);require(state['inside_certified_horizon'] is True and state['command']==row['actual_returned_control'],'actual integer-frame command phase differs from regenerated bank')
        current=dict(frame=row['frame'],rawnow=row['raw_time_s'],step=row['step'],own=row['current_own_state'],world_id=row['world_id'],
            geometry_sha256=row['geometry_sha256'],tracking_extent=oldproof['road']['physical_extent'],own_body_actor_id=row['own_body_actor_id'],own_body_world_vertices=row['own_body_world_vertices'])
        checked=tracking(current,context);require(checked.get('consistent') is True,'actual own body/state outside regenerated command bank: '+str(checked.get('reason')))
        results.append(dict(frame=row['frame'],monitor_sha256=digest(checked),command_index=state['absolute_hold_index']))
    check_manifest(trial,manifest);check_import_paths(trial,manifest)
    output.write_text(json.dumps(dict(verified=True,schedule_sha256=envelope['sha256'],model_sha256=envelope['identity']['model_sha256'],
        bundle_sha256=sha(data['bundle']),original_full_proof_sha256=digest(oldproof),replayed_full_proof_sha256=digest(proof),
        physical_proof_equal_ignoring_only_declared_cache_counters=True,ignored_cache_counters=omitted,
        frames_checked=len(results),frames=results,wall_seconds=time.monotonic()-started,source_tree=str(runtime),
        scope='independent frozen-source full2s physical proof, actual wire phase and actual current-own monitor replay; finite engineering assumptions remain'),sort_keys=True)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('trial',type=Path,nargs='?');parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--expected-source-manifest-sha256');parser.add_argument('--worker',type=Path)
    args=parser.parse_args()
    if args.worker:
        # With --worker REQUEST OUTPUT, argparse places OUTPUT in trial.
        worker(args.worker,args.trial)
    else:
        require(args.trial is not None and args.output is not None,'trial and output are required')
        result=audit(args.trial,args.expected_source_manifest_sha256);args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
