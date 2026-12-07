"""Replay one native planning input without running a simulator or model."""
import argparse
from collections import Counter
import cProfile
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pstats
import sys
import time
from types import SimpleNamespace as NS

import carla
import numpy as np


def recorded_raw_tracks(row):
    originals,seen = [],set()
    for original in row.get('tracks',[]):
        t = dict(original)
        if t.get('acceleration_support'):
            state=t.pop('acceleration_support')
            t['xy']=state['base_xy']
            if state['base_extent_knots'] is None:t.pop('extent_knots',None)
            else:t['extent_knots']=state['base_extent_knots']
        state = t.get('motion_support',{})
        if state.get('state')=='possible_pedestrian_start_crossing':
            continue
        if state.get('state')=='observed_cv_initialization_range':
            xy = np.asarray(t['xy'])
            velocity = np.asarray(state['original_velocity_mps'])
            current = (xy[-1]-xy[0])/((len(xy)-1)*row['dt'])
            t['xy'] = (xy[0]-t['age']*(current-velocity)+np.arange(len(xy))[:,None]*row['dt']*velocity).tolist()
        if state.get('state') in ('vehicle_velocity_unobserved','vehicle_velocity_unobserved_nominal'):
            key = (t['source'],t['id'])
            if key in seen:
                continue
            seen.add(key)
            t['yaw'] = state.get('measured_body_yaw_rad',t['yaw'])
            t['extent'] = state.get('measured_body_extent',t['extent'])
        t.pop('extent_knots',None)
        t.pop('motion_support',None)
        t.pop('occupancy_role',None)
        if t['source']!='low_lidar':
            t.setdefault('velocity_momentum',.65)
        originals.append(t)
    return originals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('trial', type=Path)
    parser.add_argument('step', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--overlap', action='store_true')
    parser.add_argument('--staged', type=Path)
    parser.add_argument('--motion-support', action='store_true')
    parser.add_argument('--new-road', action='store_true')
    parser.add_argument('--visibility-unknown', action='store_true')
    parser.add_argument('--planner-source', type=Path)
    parser.add_argument('--visibility-sample', type=Path)
    parser.add_argument('--sampled-contact', action='store_true')
    parser.add_argument('--verify-sampled', action='store_true')
    parser.add_argument('--geometry-visibility', action='store_true')
    parser.add_argument('--prepared-source', type=Path)
    parser.add_argument('--command-source', type=Path)
    parser.add_argument('--motion-source',type=Path)
    parser.add_argument('--benchmark-broadphase',type=Path)
    parser.add_argument('--generation-breakdown', action='store_true')
    parser.add_argument('--repeat-generation',type=int,default=1)
    parser.add_argument('--benchmark-ranking', action='store_true')
    parser.add_argument('--force-pose', action='store_true')
    parser.add_argument('--contact-diagnostics', action='store_true')
    parser.add_argument('--benchmark-sampled', action='store_true')
    parser.add_argument('--road-diagnostics', action='store_true')
    parser.add_argument('--road-reentry-negatives',action='store_true')
    parser.add_argument('--terminal-reference-source',type=Path)
    parser.add_argument('--recover-terminal-reference',action='store_true')
    parser.add_argument('--following-intent',action='store_true')
    parser.add_argument('--acceleration-history',action='store_true')
    parser.add_argument('--benchmark-kinematic-source',type=Path)
    parser.add_argument('--rear-escape',action='store_true')
    parser.add_argument('--rear-escape-source',type=Path)
    parser.add_argument('--measured-curvature',action='store_true')
    parser.add_argument('--proposal-method',choices=('grid','cem','mppi','frenet','nmpc'),default='grid')
    parser.add_argument('--reference-only',action='store_true')
    parser.add_argument('--optimizer-field-check',action='store_true')
    parser.add_argument('--optimizer-model-check',action='store_true')
    parser.add_argument('--lean-observations',action='store_true')
    parser.add_argument('--mppi-temperature',type=float)
    parser.add_argument('--mppi-native-warm',action='store_true')
    args = parser.parse_args()
    trial = args.trial.resolve()
    os.environ['TRUSTRISK_NAV_ROUTE'] = str(trial/'navigation_route.json')
    root = next(p for p in trial.parents if (p/'simulation').is_dir())
    sys.path[:0] = [str(args.staged.resolve() if args.staged else trial), str(root/'simulation/leaderboard'),
                   str(root/'simulation/scenario_runner')]
    from l2_field.risk_planner import RiskSession
    from l2_field.field import OccupancyField
    from l2_field.ranking_field_batch import RankingQuery
    from l2_field.junction_road import validate_road
    from l2_field.contact import continuous_contact
    if args.lean_observations:
        from l2_field.nominal_contact import check as continuous_contact
    import team_code.trustrisk.multilevel_decision as module
    source = root/'experiments/risk_field_decision/candidates/round_method/fast_round.py'
    if args.planner_source:
        source = args.planner_source.resolve()
    for name in ('command_conditioning','corroborated_motion','forecast_layers','acceleration_trend','prediction_support','road_surface','visibility_evidence','junction_visibility','numeric_control','prepared_commands','sampled_contact','motion_family','curve_sampling','pose_curves','pool_ranking','following_intent','signal_geometry'):
        dependency_path = (args.command_source.resolve() if name=='command_conditioning' and args.command_source else
            args.motion_source.resolve() if name=='motion_family' and args.motion_source else
            args.prepared_source.resolve() if name=='prepared_commands' and args.prepared_source else source.with_name(name+'.py'))
        spec = importlib.util.spec_from_file_location('l2_field.'+name,str(dependency_path))
        dependency = importlib.util.module_from_spec(spec)
        sys.modules['l2_field.'+name] = dependency
        spec.loader.exec_module(dependency)
        setattr(sys.modules['l2_field'],name,dependency)
    from l2_field import curve_fallback
    if 'shape=sample_curve(' not in Path(curve_fallback.__file__).read_text():
        curve_text=Path(curve_fallback.__file__).read_text()
        curve_text=curve_text[:curve_text.index('\ndef stage(')]
        anchor='    stations=sampling_stations(float(arc[-1]))\n    shape=spline(stations)'
        if curve_text.count(anchor)==1:
            anchor_line='    anchors=np.unique(np.r_[0.,join,np.arange(join+4.,arc[-1],4.),arc[-1]])'
            curve_text=curve_text.replace(anchor_line,anchor_line+'\n    if len(anchors)>2 and anchors[-1]-anchors[-2]<.2:anchors=np.delete(anchors,-2)')
            curve_text=curve_text.replace(anchor,'    from .curve_sampling import sample_curve\n    shape=sample_curve(spline,float(arc[-1]))\n    if shape is None:return None')
            exec(compile(curve_text,'<counterfactual_adaptive_C2_sampling>','exec'),curve_fallback.__dict__)
    if args.planner_source:
        source = args.planner_source.resolve()
    spec = importlib.util.spec_from_file_location('l2_field.working_round', str(source))
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    row, prepared, previous_shift = None, None, 0.
    previous_mppi = None
    observed_hits = {}
    for raw in (trial/'field_frames.jsonl').open():
        value = json.loads(raw)
        for track in value.get('tracks',[]):
            key = (track.get('source'),track.get('id'))
            if value['step'] <= args.step and track.get('age',0.) < .05:
                observed_hits[key] = observed_hits.get(key,0)+1
        if value['step'] < args.step and value.get('gate') == 'selected':
            previous_shift = float(value['shift'])
        if value['step'] < args.step and value.get('trajectory_optimizer',{}).get('optimized_control_programmes'):
            previous_mppi = value['trajectory_optimizer']['optimized_control_programmes'][0]
        if value['step'] == args.step:
            row = value
        if prepared is None:
            prepared = next((c['prepared_control'] for c in value.get('candidates', [])
                             if c.get('gate') == 'accepted'), None)
        if row is not None and prepared is not None:
            break
    if row is None:
        raise ValueError('Missing recorded state')
    if prepared is None:
        identity = json.loads((trial/'M2_C0_navigation_control.identity.json').read_text())
        prepared = dict(request=dict(physics=identity['execution_geometry']['execution_physics']))
    huds = {r['step']: r for r in map(json.loads, (trial/'decision_hud.jsonl').open())}
    hud = huds[args.step]
    control = row['previous_held_control']
    physics = prepared['request']['physics']
    x, y, yaw = hud['scene'][3:6]
    z = .05
    rotation = [0.,yaw,0.]
    if row.get('ego_pose_world'):
        x,y,z,yaw = row['ego_pose_world']
        rotation = row.get('ego_rotation_deg',[0.,yaw,0.])
    pose = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=rotation[0],yaw=rotation[1],roll=rotation[2]))
    forward, right = pose.get_forward_vector(), pose.get_right_vector()
    speed = row['ego_speed_mps']
    previous_hud = huds[max(0, args.step-1)]
    delta = (np.asarray([x, y])-np.asarray(previous_hud['scene'][3:5]))/.05
    lateral = float(delta @ [right.x, right.y])
    velocity = carla.Vector3D(x=forward.x*speed+right.x*lateral,
                             y=forward.y*speed+right.y*lateral)
    if row.get('ego_velocity_world'):
        velocity = carla.Vector3D(*row['ego_velocity_world'])
    roadmap = carla.Map('Town05', (trial/'Town05_geometry.xodr').read_text())
    actor = NS(id=200, get_transform=lambda: pose,
               get_world=lambda: NS(get_map=lambda: roadmap),
               get_control=lambda: NS(**control), get_velocity=lambda: velocity,
               get_speed_limit=lambda: 50.)
    manager = module.MultiLevelDecisionManager({})
    manager._current_ego_actor = actor
    manager._current_ego_speed = speed
    manager._current_timestamp = row['now']
    manager._decision_max_speed = 8.
    manager._ego_extent = lambda: row['ego_extent']
    manager._progressive_execution_physics = (physics['wheelbase_m'],
        physics['maximum_steer_angle_rad'], physics['steering_curve_kmh'])
    own_geometry = trial/'M2_C0_navigation_control.identity.json'
    if own_geometry.is_file():
        manager._progressive_execution_geometry = json.loads(own_geometry.read_text())['execution_geometry']
    manager._road_validation_context = (roadmap, pose)
    reference = np.asarray(row.get('reference',[]))
    manager._progressive_road_reference = reference
    session = RiskSession.__new__(RiskSession)
    session.manager, session.module = manager, module
    session.streams = NS(yaw=math.radians(yaw),origin=np.asarray([x,y]))
    session.agent, session._previous_held_control = NS(step=args.step), control
    session._effective_extent = row['ego_extent']
    session.last_shift = previous_shift
    session._round_search_failed = bool(args.force_pose)
    session._round_planned_following_wait = False
    curvature_measurement=None
    if args.measured_curvature and speed>.3:
        command_curvature=planner.lattice._current_curvature(manager)
        previous_yaw=previous_hud['scene'][5]
        yaw_rate=math.radians((yaw-previous_yaw+180.)%360.-180.)/.05
        session._round_measured_curvature=yaw_rate/speed
        planner.lattice._current_curvature=lambda _:session._round_measured_curvature
        curvature_measurement=dict(command_based=command_curvature,
            measured_from_last_native_pose_interval=session._round_measured_curvature,
            scope='causal0.05s own-pose finite difference, not instantaneous yaw-rate measurement')
    session.fixed_route_corridor()
    terminal_reference_report = None
    if args.terminal_reference_source:
        spec = importlib.util.spec_from_file_location('counterfactual_terminal_reference',str(args.terminal_reference_source.resolve()))
        terminal_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(terminal_module)
        if len(reference)<2 or args.recover_terminal_reference:
            import inspect
            extra={}
            if 'origin_road_support' in inspect.signature(terminal_module.recover_terminal_reference).parameters:
                extra['origin_road_support']=planner.validate_surface(session,np.zeros((1,2)),actor,None)
            reference,terminal_reference_report = terminal_module.recover_terminal_reference(
                session._published_world_route,pose,roadmap,manager._world_to_local,**extra)
            if reference is None:
                raise ValueError('Recorded exhausted navigation recovery failed: '+str(terminal_reference_report))
        else:
            reference,terminal_reference_report = terminal_module.extend_terminal_reference(reference,
                session._published_world_route,pose,roadmap,manager._world_to_local)
        manager._progressive_road_reference = reference
    visibility_report = None
    if args.reference_only:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        reference_report=dict(step=args.step,scope='public terminal reference construction only; no reconstructed empty-field safety credit',
            terminal_reference=terminal_reference_report,reference=reference.tolist())
        args.output.write_text(json.dumps(reference_report,indent=2)+'\n')
        print(json.dumps(reference_report));return
    action_cap = 8.
    if args.visibility_unknown or args.visibility_sample:
        from l2_field import junction_visibility as visibility
        from l2_field.visibility_evidence import VisibilityEvidence,calibrated_scan
        if args.visibility_sample:
            sample = np.load(str(args.visibility_sample))
            stamp = float(sample['timestamp'])
            scans = [calibrated_scan('ego',stamp,sample['ego'],sample['ego_matrix'])]
            if len(sample['rsu']):
                scans.append(calibrated_scan('rsu',stamp,sample['rsu'],sample['rsu_matrix']))
            visibility.measured_visibility = lambda *_: VisibilityEvidence(scans,stamp)
        else:
            visibility.measured_visibility = lambda *_: VisibilityEvidence([],row['now'])
        action_cap,visibility_report = visibility.limit(session,actor,reference,8.)
    tracks = list(row['tracks'])
    if args.motion_support:
        from l2_field.prediction_support import prepare_tracks
        from l2_field.corroborated_motion import share
        for previous in map(json.loads,(trial/'field_frames.jsonl').open()):
            if previous['step']>=args.step:
                break
            if previous.get('tracks'):
                share(recorded_raw_tracks(previous),previous['dt'],manager)
                if args.acceleration_history and previous.get('ego_pose_world'):
                    from l2_field.acceleration_trend import apply as acceleration_support
                    px,py,pz,pa=previous['ego_pose_world']
                    pr=previous.get('ego_rotation_deg',[0.,pa,0.])
                    prior_pose=carla.Transform(carla.Location(px,py,pz),carla.Rotation(pitch=pr[0],yaw=pr[1],roll=pr[2]))
                    current_transform=actor.get_transform
                    actor.get_transform=lambda:prior_pose
                    manager._current_timestamp=previous['now']
                    acceleration_support(previous['tracks'],previous['dt'],manager)
                    actor.get_transform=current_transform
                    manager._current_timestamp=row['now']
        originals = []
        seen_births = set()
        for t in tracks:
            state = t.get('motion_support',{})
            if state.get('state')=='possible_pedestrian_start_crossing':
                continue
            if state.get('state') == 'observed_cv_initialization_range':
                t = dict(t)
                xy = np.asarray(t['xy'])
                track_velocity = np.asarray(state['original_velocity_mps'])
                current_velocity = (xy[-1]-xy[0])/((len(xy)-1)*row['dt'])
                t['xy'] = (xy[0]-t['age']*(current_velocity-track_velocity)+np.arange(len(xy))[:,None]*row['dt']*track_velocity).tolist()
            t = dict(t)
            if state.get('state') in ('vehicle_velocity_unobserved','vehicle_velocity_unobserved_nominal'):
                key = (t.get('source'),t.get('id'))
                if key in seen_births:
                    continue
                seen_births.add(key)
                if state.get('measured_body_yaw_rad') is not None:
                    t['yaw'] = state['measured_body_yaw_rad']
                    t['extent'] = state['measured_body_extent']
            t.pop('extent_knots',None)
            t.pop('motion_support',None)
            t.pop('occupancy_role',None)
            originals.append(t)
        tracks = originals
        tracks = [dict(t,hits=t.get('hits',observed_hits.get((t.get('source'),t.get('id')),1)),
                       velocity_momentum=.65) if t.get('source')!='low_lidar' else t for t in tracks]
        tracks = prepare_tracks(tracks,row['dt'],manager)
    if args.overlap:
        tracks.append(dict(id='overlap_negative',source='fused',label=0,
            xy=[[0.,0.]]*11,sigma=[.1]*11,extent=[2.,1.],yaw=0.,confidence=1.))
    lean_receipt=None
    if args.lean_observations:
        from l2_field.observed_only import simplify
        tracks,lean_receipt=simplify(tracks)
    field = OccupancyField(tracks, row['dt'])
    query = RankingQuery(field)
    report = dict(step=args.step, original_gate=row['gate'], raw_level=row.get('original_level'),
        original_final_level=hud['level'], scope='recorded input replay; not a native result',
        source=str(source), current_pose=[x,y,yaw], extent=row['ego_extent'])
    report['terminal_reference'] = terminal_reference_report
    report['curvature_measurement']=curvature_measurement
    if args.following_intent:
        from l2_field.following_intent import update as counterfactual_following_intent
        following = counterfactual_following_intent(session,tracks,reference,actor)
        report['following_intent'] = following
        if following.get('recovery_required'):
            session._round_recovery_enabled = True
        if following['required']:
            action_cap = min(action_cap,float(following['target_cap_mps']))
            row['offset_choices'] = [0.]
            session._round_planned_following_wait = True
    report['overlap_negative'] = args.overlap
    report['motion_support'] = args.motion_support
    report['new_road_surface'] = args.new_road
    report['lean_observations']=lean_receipt
    if args.optimizer_field_check:
        import torch
        from l2_field.mppi_native import TensorField
        random = np.random.RandomState(2000)
        poses = random.uniform([-8.,-4.,-math.pi],[8.,20.,math.pi],size=(128,3))
        times = random.uniform(0.,2.,size=128)
        tensor_field = TensorField(field,session._effective_extent,torch.device('cuda'))
        actual = tensor_field.query(torch.as_tensor(poses,device='cuda',dtype=torch.float32),
            torch.as_tensor(times,device='cuda',dtype=torch.float32)).cpu().numpy()
        expected = field.query(poses[:,0],poses[:,1],times,poses[:,2],*session._effective_extent)
        maximum = float(np.max(np.abs(actual-expected)))
        report['optimizer_field_check'] = dict(queries=len(times),maximum_absolute_error=maximum,
            tolerance=2e-5,passed=maximum<2e-5,scope='float32 GPU proposal risk vs original float64 risk; hard checks unchanged')
        assert report['optimizer_field_check']['passed']
    report['ego_state_scope'] = ('exact_native_own_pose_rotation_velocity' if row.get('ego_velocity_world')
        else 'recorded_HUD_pose_and_reconstructed_pose_difference_velocity')
    report['unknown_visibility_experiment'] = visibility_report
    if args.visibility_sample:
        report['visibility_sample_step'] = int(sample['step'])
        report['visibility_same_frame'] = int(sample['step']) == args.step
        if not report['visibility_same_frame']:
            report['scope'] = 'Counterfactual geometry study with a held older scan; not same-frame evidence or a native result'
    if args.motion_support:
        report['support_replay_scope'] = 'Actual single-source hits; fused fresh-hit counts reconstructed from recorded consecutive field observations, actual0.65 tracker configuration'
        report['new_vehicle_tracks'] = [dict(id=t['id'],source=t['source'],hits=t['hits']) for t in tracks
            if t.get('motion_support',{}).get('state') == 'vehicle_velocity_unobserved']
    profile = cProfile.Profile()
    session.frame=dict(roi_bounds=row['roi_bounds'],reference=reference.tolist())
    if args.proposal_method in ('cem','mppi','frenet','nmpc'):
        from importlib import import_module
        session._diagnostic_model_compare=args.optimizer_model_check
        planner.validate_surface(session,np.zeros((1,2)),actor,reference)
        module_name={'cem':'cem_frenet','mppi':'mppi_native','frenet':'frenet_native','nmpc':'nmpc_native'}[args.proposal_method]
        method_module=import_module('l2_field.'+module_name)
        if args.proposal_method == 'mppi' and args.mppi_temperature is not None:
            original_mppi=method_module.MPPI
            def replay_temperature(*positional,**keywords):
                keywords['lambda_']=args.mppi_temperature
                return original_mppi(*positional,**keywords)
            method_module.MPPI=replay_temperature
            report['mppi_temperature_override']=args.mppi_temperature
        if args.proposal_method == 'mppi' and args.mppi_native_warm:
            import torch
            session._mppi_warm=torch.as_tensor(previous_mppi,device='cuda',dtype=torch.float32)
            report['mppi_warm_scope']='previous native optimized programme, then the ordinary one-step shift'
        planner.action_pool=method_module.search
    profile.enable()
    start = time.perf_counter()
    generation_details = []
    if args.generation_breakdown:
        original_model = planner.geometry_model
        def described_geometry(manager,geometry,limit):
            value = original_model(manager,geometry,limit)
            points = planner.lattice._points(np.vstack(([0.,0.],np.asarray(geometry,dtype=np.float32))))
            delta = np.diff(points,axis=0)
            arc = np.r_[0.,np.cumsum(np.linalg.norm(delta,axis=1))]
            heading = np.unwrap(np.r_[0.,np.arctan2(delta[:,0],delta[:,1])])
            kappa = np.r_[0.,np.abs(np.diff(heading))/np.maximum(np.diff(arc),1e-5)]
            generation_details.append(dict(accepted=value is not None,arc_m=float(arc[-1]),
                kmax=float(kappa.max()),initial_curvature=planner.lattice._current_curvature(manager),
                first_heading_deg=math.degrees(float(heading[1])),
                cap=value['cap'] if value else None))
            return value
        planner.geometry_model = described_geometry
    if args.geometry_visibility or args.proposal_method in ('cem','mppi','frenet','nmpc'):
        pool = list(planner.action_pool(session,reference,row['offset_choices'],action_cap,
            actor if args.geometry_visibility else None,field))
    else:
        pool = list(planner.action_pool(session, reference, row['offset_choices'], action_cap))
    report['generation_ms'] = (time.perf_counter()-start)*1000.
    if args.proposal_method in ('cem','mppi','frenet','nmpc'):
        report['trajectory_optimizer']=session.frame.get('trajectory_optimizer')
    if args.repeat_generation>1:
        samples = [report['generation_ms']]
        for _ in range(args.repeat_generation-1):
            tick = time.perf_counter()
            pool = list(planner.action_pool(session,reference,row['offset_choices'],action_cap,
                actor if args.geometry_visibility else None,field))
            samples.append(1000.*(time.perf_counter()-tick))
        report['generation_repeats_ms'] = samples
    if args.generation_breakdown:
        report['generation_breakdown'] = generation_details
    signature = hashlib.sha256()
    for shift,candidate in pool:
        prepared = candidate._round_prepared
        signature.update(json.dumps([shift,candidate.name,candidate.command_speed,
            [prepared['result'][k] for k in ('steer','throttle','brake')]]).encode())
        for path in [candidate.path.points,candidate.waypoints]+candidate.execution_bounds:
            signature.update(np.asarray(path).tobytes())
    report['whole_action_pool_sha256'] = signature.hexdigest()
    if args.benchmark_kinematic_source:
        profile.disable()
        module_name='l2_field.vector_kinematic_prototype'
        spec=importlib.util.spec_from_file_location(module_name,str(args.benchmark_kinematic_source.resolve()))
        alternate=importlib.util.module_from_spec(spec);spec.loader.exec_module(alternate)
        motion_module=sys.modules['l2_field.motion_family'];original_validation=motion_module.validate_responses
        def generate():
            return list(planner.action_pool(session,reference,row['offset_choices'],action_cap,
                actor if args.geometry_visibility else None,field if args.geometry_visibility else None))
        def complete_signature(values):
            digest=hashlib.sha256()
            for shift,c in values:
                digest.update(json.dumps([shift,c.name,c.command_speed,c.kinematic_proof,
                    c._round_prepared['result']],sort_keys=True).encode())
                for array in [c.path.points,c.waypoints]+c.execution_bounds:digest.update(np.asarray(array).tobytes())
            return digest.hexdigest()
        hashes=set();elapsed={'original':[],'vector':[]}
        for label in ('original','vector','vector','original','original','vector','vector','original'):
            motion_module.validate_responses=original_validation if label=='original' else alternate.validate_responses
            tick=time.perf_counter();values=generate();elapsed[label].append(1000.*(time.perf_counter()-tick))
            hashes.add(complete_signature(values))
        motion_module.validate_responses=original_validation
        report['kinematics_benchmark']=dict(samples_ms=elapsed,
            original_median_ms=float(np.median(elapsed['original'])),
            vector_median_ms=float(np.median(elapsed['vector'])),
            whole_pool_geometry_command_kinematic_proofs_identical=len(hashes)==1,
            scope='Warm alternating complete candidate generation; no native whole-scene speed claim')
        assert len(hashes)==1,'Vector kinematics changed the complete action pool'
        profile.enable()
    if args.benchmark_ranking:
        from l2_field.pool_ranking import scores
        sampled = [c for _,c in pool]
        stamp = time.perf_counter()
        serial = np.asarray([field.score(c,manager.planner_dt,session._effective_extent,query) for c in sampled])
        serial_ms = 1000.*(time.perf_counter()-stamp)
        stamp = time.perf_counter()
        batch = scores(field,sampled,manager.planner_dt,session._effective_extent)
        report['ranking_benchmark'] = dict(serial_ms=serial_ms,
            batched_ms=1000.*(time.perf_counter()-stamp),bit_identical=bool(np.array_equal(serial,batch)),
            maximum_absolute_error=float(np.max(np.abs(serial-batch))) if len(serial) else 0.)
    from l2_field.sampled_contact import contacts
    sampled_start = time.perf_counter()
    known_contacts = contacts(field,[c for _,c in pool],manager.planner_dt,session._effective_extent)
    report['sampled_contact_ms'] = 1000.*(time.perf_counter()-sampled_start)
    report['sampled_contact_rejections'] = int(known_contacts.sum())
    if args.benchmark_sampled:
        old_path = (args.staged.resolve() if args.staged else trial)/'l2_field/sampled_contact.py'
        spec = importlib.util.spec_from_file_location('l2_field.old_sampled_contact',str(old_path))
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        sampled = [c for _,c in pool]
        stamp = time.perf_counter()
        old = previous.contacts(field,sampled,manager.planner_dt,session._effective_extent)
        old_ms = 1000.*(time.perf_counter()-stamp)
        stamp = time.perf_counter()
        new = contacts(field,sampled,manager.planner_dt,session._effective_extent)
        new_ms = 1000.*(time.perf_counter()-stamp)
        nodes = np.asarray([[np.vstack(([0.,0.],p)) for p in [c.waypoints]+list(c.execution_bounds)] for c in sampled])
        from l2_field.sampled_contact import batch_yaws
        from team_code.trustrisk.physical_geometry import path_yaws
        old_yaw = np.asarray([[np.r_[0.,path_yaws(p[1:])] for p in paths] for paths in nodes])
        new_yaw = batch_yaws(nodes)
        report['sampled_benchmark'] = dict(original_ms=old_ms,batched_ms=new_ms,
            contact_bits_identical=bool(np.array_equal(old,new)),
            all_heading_bits_identical=bool(np.array_equal(old_yaw,new_yaw)),
            maximum_heading_error=float(np.max(np.abs(old_yaw-new_yaw))))
        assert report['sampled_benchmark']['contact_bits_identical']
    if args.contact_diagnostics:
        short = sorted(pool,key=lambda item:float(np.linalg.norm(item[1].waypoints[-1])))[:3]
        report['shortest_motion'] = [dict(name=c.name,speed=c.command_speed,
            xy=c.waypoints.tolist(),bounds=[p.tolist() for p in c.execution_bounds],
            first_contact=continuous_contact(field,c,manager.planner_dt,session._effective_extent)) for _,c in short]
        report['contact_tracks'] = []
        report['borrowed_motion'] = [dict(source=t['source'],id=t['id'],evidence=t['motion_corroboration'])
            for t in field.tracks if t.get('motion_corroboration')]
        for track in field.tracks:
            isolated = OccupancyField([track],field.dt)
            rejected_by = contacts(isolated,[c for _,c in pool],manager.planner_dt,session._effective_extent)
            current = float(isolated.query(np.asarray([0.]),np.asarray([0.]),np.asarray([0.]),0.,*session._effective_extent)[0])
            if rejected_by.any() or current>=1.:
                report['contact_tracks'].append(dict(source=track['source'],id=track['id'],
                    center=track['xy'][0],extent=track['extent'],yaw=track['yaw'],age=track.get('age'),
                    current_occupancy=current,rejected=int(rejected_by.sum()),support=track.get('motion_support')))
    if args.verify_sampled:
        proofs = [continuous_contact(field,pool[i][1],manager.planner_dt,session._effective_extent)
            for i in np.flatnonzero(known_contacts)]
        report['batch_rejection_matches_original_sweep'] = all(not p['ok'] for p in proofs)
        report['batch_original_reasons'] = dict(Counter(p['reason'] for p in proofs))
        assert report['batch_rejection_matches_original_sweep']
    if args.benchmark_broadphase:
        contact_module = sys.modules['l2_field.contact']
        old_gap,old_sample,old_certificate = contact_module._interval_gap,contact_module._sample_contact,contact_module.continuous_contact
        spec = importlib.util.spec_from_file_location('broadphase_experiment',str(args.benchmark_broadphase.resolve()))
        broadphase = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(broadphase)
        broadphase.install(contact_module)
        new_gap,new_sample,new_certificate = contact_module._interval_gap,contact_module._sample_contact,contact_module.continuous_contact
        chosen = np.unique(np.linspace(0,max(0,len(pool)-1),min(32,len(pool))).astype(int))
        # Warm target-only interpolation in both orders before the comparison.
        for index in chosen:
            new_certificate(field,pool[index][1],manager.planner_dt,session._effective_extent)
        contact_module._interval_gap,contact_module._sample_contact = old_gap,old_sample
        stamp = time.perf_counter()
        before = [old_certificate(field,pool[i][1],manager.planner_dt,session._effective_extent) for i in chosen]
        before_ms = 1000.*(time.perf_counter()-stamp)
        contact_module._interval_gap,contact_module._sample_contact = new_gap,new_sample
        stamp = time.perf_counter()
        after = [new_certificate(field,pool[i][1],manager.planner_dt,session._effective_extent) for i in chosen]
        after_ms = 1000.*(time.perf_counter()-stamp)
        contact_module._interval_gap,contact_module._sample_contact,contact_module.continuous_contact = old_gap,old_sample,old_certificate
        report['broadphase_benchmark'] = dict(candidates=len(chosen),original_ms=before_ms,broadphase_ms=after_ms,
            decisions_identical=all(a['ok']==b['ok'] for a,b in zip(before,after)),
            invalid_acceptances=[int(i) for i,a,b in zip(chosen,before,after) if not a['ok'] and b['ok']],
            original_success=sum(p['ok'] for p in before),new_success=sum(p['ok'] for p in after),
            scope='Full continuous horizon on32 recorded candidate inputs, original near-target algorithm and all thresholds retained')
    original_choice = next((c for c in row.get('candidates',[]) if c.get('gate')=='accepted'),None)
    if original_choice:
        same = next((c for _,c in pool if c.name==original_choice['path']),None)
        if same is not None:
            proof = continuous_contact(field,same,manager.planner_dt,session._effective_extent)
            report['original_choice_contact'] = {k:proof.get(k) for k in ('ok','reason','intervals_checked')}
            expected = field.score(same,manager.planner_dt,session._effective_extent)
            vectorized = field.score(same,manager.planner_dt,session._effective_extent,query)
            report['vectorized_risk_matches'] = bool(np.allclose(expected,vectorized,atol=1e-12,rtol=0.))
    ranked = []
    progress = planner.route_progress(reference,[c.waypoints[-1] for _,c in pool]) if pool and hasattr(planner,'route_progress') else None
    for pool_index,(shift, candidate) in enumerate(pool):
        mean, peak = field.score(candidate, manager.planner_dt, session._effective_extent, query)
        travel = float(np.linalg.norm(np.diff(np.vstack(([0.,0.],candidate.waypoints)),axis=0),axis=1).sum())
        advance = travel if progress is None else float(progress[pool_index])
        cost=(planner.action_cost(session,candidate,shift,advance,mean,peak)[0]
            if hasattr(planner,'action_cost') else
            -2.*advance+.15*mean+.1*peak+.12*shift*shift+.25*(shift-session.last_shift)**2)
        ranked.append((cost, len(ranked), candidate, shift))
    report['ranked_shortlist']=[dict(name=c.name,speed=float(c.command_speed),
        shift=float(shift),cost=float(cost),progress_m=float(progress[i]) if progress is not None else None,
        command={k:float(c._round_prepared['result'][k]) for k in ('steer','throttle','brake')})
        for cost,i,c,shift in sorted(ranked)[:12]]
    rejected = Counter()
    calls = Counter()
    contact_rejections = []
    certificates = hashlib.sha256()
    first_rejections = []
    selected = None
    from l2_field.progress_preference import order
    # Adapt replay tuple layout to the actual runtime ordering.
    ordering=order([(cost,i,shift,c) for cost,i,c,shift in ranked],
        [dict(progress_m=float(planner.route_progress(reference,[c.waypoints[-1]])[0]),speed=c.command_speed) for shift,c in pool],
        manager._current_ego_speed)
    for cost, index, shift, candidate in ordering:
        if args.sampled_contact and known_contacts[index]:
            rejected['sampled_footprint_contact'] += 1
            continue
        prefix, prepared = planner.control_prefix(session, candidate, actor)
        if args.lean_observations:
            candidate.waypoints[0]=prefix[-1]
            candidate.execution_bounds=[candidate.waypoints,candidate.waypoints]
            candidate._round_actual_prefix=prefix
        command = prepared['result']
        delta = np.diff(np.vstack(([0.,0.],prefix)),axis=0)
        heading = candidate._round_prefix_body_yaws
        risk = field.query(prefix[:,0],prefix[:,1],np.arange(1,5)*.05,heading,*session._effective_extent)
        if not args.lean_observations and float(np.max(risk)) >= 1.:
            rejected['actual_command_contact'] += 1
            continue
        road_path = np.vstack((prefix,candidate.execution_bounds[-1][1:]))
        road = (planner.validate_surface(session,road_path,actor,reference,candidate._round_prefix_body_yaws) if args.new_road else
                validate_road(manager,road_path,actor,reference,module.validate_road,session._connector_association))
        calls['road'] += 1
        if not road['ok']:
            rejected['road'] += 1
            if len(first_rejections) < 16:
                first_rejections.append(dict(path=candidate.name,speed=candidate.command_speed,shift=shift,geometry=candidate.path.points.tolist(),execution_bounds=[p.tolist() for p in candidate.execution_bounds],prefix_local=prefix.tolist(),road_path=road_path.tolist(), **{k:road.get(k) for k in ('reason','sample','excess')}))
            continue
        contact = continuous_contact(field, candidate, manager.planner_dt, session._effective_extent)
        certificates.update(json.dumps(contact,sort_keys=True,separators=(',',':')).encode())
        calls['contact'] += 1
        if not contact['ok']:
            rejected['contact'] += 1
            if len(contact_rejections)<3:
                contact_rejections.append(dict(path=candidate.name,reason=contact.get('reason'),
                    target=contact.get('hypotheses',[])[-1:],certificate=contact,
                    path_points=candidate.waypoints.tolist(),
                    body_prefix_yaws=candidate._round_prefix_body_yaws.tolist()))
            continue
        selected = dict(name=candidate.name, speed=candidate.command_speed, shift=shift,
            command={k:command[k] for k in ('steer','throttle','brake')},
            contact_ok=contact['ok'],road_ok=road['ok'],cost=cost)
        if args.proposal_method in ('mppi','frenet','nmpc'):
            from l2_field.prepared_commands import materialize
            actual_prepared = materialize(session,candidate,prepared)
            selected['materialized_command_matches'] = all(actual_prepared['result'][k]==command[k]
                for k in ('steer','throttle','brake'))
            selected['retained_speed_program'] = actual_prepared.get('future_target_speeds_mps')
        selected['road_proof'] = road
        if args.road_reentry_negatives:
            cases = []
            for kappa in (-.4,-.2,0.,.2,.4):
                for length in (1.,2.,4.):
                    stations = np.linspace(.1,length,40)
                    path = (np.column_stack(((1.-np.cos(kappa*stations))/kappa,np.sin(kappa*stations)/kappa))
                        if kappa else np.column_stack((np.zeros(len(stations)),stations)))
                    check = planner.validate_surface(session,path,actor,reference)
                    cases.append(dict(curvature=kappa,travel=length,**check))
            report['road_reentry_negative_paths'] = cases
        selected['held_prefix_world'] = manager._local_to_world(prefix,pose).tolist()
        selected['observed_next_poses_world'] = [huds[s]['scene'][3:6]
            for s in range(args.step+1,args.step+5) if s in huds]
        if args.road_diagnostics:
            surface = session._round_road_surface
            spec = importlib.util.spec_from_file_location('l2_field.recorded_road_surface',str(trial/'l2_field/road_surface.py'))
            previous_road = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(previous_road)
            legacy = previous_road.RoadSurface(surface.corridor,
                (trial/'Town05_geometry.xodr').read_bytes(),session._published_world_route)
            report['original_road_same_control'] = legacy.check(manager,road_path,actor,reference)
            position = np.asarray([pose.location.x,pose.location.y,pose.location.z])
            nearest = int(np.argmin(np.linalg.norm(surface.route-position,axis=1)))
            low,high = max(0,nearest-10),min(len(surface.route),nearest+61)
            topology = surface.corridor.context['topology']
            ids = {i for i,a in enumerate(topology['anchors']) if low<=a['route_index']<high}
            allowed = {(a['road_id'],a['section_index'],a['lane_id']) for i,a in enumerate(topology['anchors']) if i in ids}
            allowed.update((e['road_id'],e['section_index'],e['to_lane_id']) for e in topology['lateral_edges'] if e['allowed'] and e['anchor_index'] in ids)
            predicted = np.asarray(selected['held_prefix_world'])
            observed = np.asarray(selected['observed_next_poses_world'])
            worlds = np.vstack((position[:2],predicted,observed[:,:2]))
            yaws = np.r_[yaw,np.degrees(candidate._round_prefix_body_yaws)+yaw,observed[:,2]]
            diagnostics = [dict(point=point.tolist(),yaw=float(a),lanes=[]) for point,a in zip(worlds,yaws)]
            for road in surface.roads:
                lo,hi = surface.bounds[road.id]
                if not np.any(np.all((worlds>=lo)&(worlds<=hi),axis=1)):
                    continue
                for key,point_ids,_,_,height,lane_yaw in road.intersections(worlds,None):
                    for i,h,a in zip(point_ids,height,lane_yaw):
                        diagnostics[i]['lanes'].append(dict(key=list(key),allowed=key in allowed,
                            yaw_degrees=float(np.degrees(-a)),height=float(h),
                            dot=float(np.cos(np.radians(yaws[i])+a))))
            report['road_match_diagnostics'] = diagnostics
        if args.geometry_visibility:
            selected['path_visibility'] = candidate._round_visibility
        break
    if args.rear_escape and selected is None:
        escape_source=args.rear_escape_source or source.with_name('rear_escape.py')
        spec=importlib.util.spec_from_file_location('l2_field.rear_escape',str(escape_source))
        emergency=importlib.util.module_from_spec(spec);sys.modules['l2_field.rear_escape']=emergency;spec.loader.exec_module(emergency)
        emergency_data={}
        answer=emergency.propose(session,pool,field,actor,reference,emergency_data,
            planner.control_prefix,planner.validate_surface,planner.materialize_command)
        report['rear_escape']=emergency_data
        if answer is not None:
            shift,candidate,prefix,prepared=answer
            report['emergency_selected']=dict(name=candidate.name,speed=candidate.command_speed,
                shift=shift,command={k:prepared['result'][k]for k in('steer','throttle','brake')},
                guarantee='L3 emergency0.6s receding rear escape; protected nonrear objects and road2s',
                no_native_credit=True)
    profile.disable()
    report.update(candidates=len(pool), rejected=dict(rejected), calls=dict(calls), selected=selected,
                  current_occupancy=float(field.query(np.asarray([0.]),np.asarray([0.]),np.asarray([0.]),0.,*session._effective_extent)[0]),
                  contact_rejections=contact_rejections,
                  checked_contact_certificates_sha256=certificates.hexdigest(),
                  forecast_cache_stats={k:v for k,v in getattr(field,'_round_forecast_cache',{}).items() if isinstance(v,int)},
                  first_rejections=first_rejections, total_ms=(time.perf_counter()-start)*1000.)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    with args.output.with_suffix('.profile.txt').open('w') as stream:
        pstats.Stats(profile,stream=stream).sort_stats('cumtime').print_stats(18)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
