"""Reject self-consistent-looking but physically or operationally false evidence."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import progressive_audit as audit


class Evidence:
    def __init__(self, folder):
        self.folder=Path(folder)
        policy=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field'
        (self.folder/'l2_field').mkdir()
        for name in ('contact.py','field.py'):
            shutil.copyfile(str(policy/name),str(self.folder/'l2_field'/name))
        (self.folder/'risk_field_agent.py').write_text('# staged agent\n')
        (self.folder/'eval_research.sh').write_text('# staged launcher\n')
        self.identity=dict(contract=audit.CONTRACT,sha256={
            str(path.relative_to(self.folder)):audit._digest(path)
            for path in self.folder.rglob('*') if path.is_file()},
            native_geometry_sha256=audit._digest(audit.ROOT/'simulation/leaderboard/team_code/trustrisk/physical_geometry.py'),
            native_parent_sha256=audit._digest(audit.ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'))
        self.result=dict(checks=dict(evaluator_exit=True),condition='C1',overlap_frames=0)
        models=[]
        for index in range(2):
            path=self.folder/('model_'+str(index)+'.bin');path.write_bytes(bytes([index]))
            models.append(dict(path=str(path),sha256=audit._digest(path),status='torch.load_returned'))
        self.result['model_hashes']=sorted(row['sha256'] for row in models)
        self.models=models
        self.loader,self.Field=audit._load_contact(self.folder,self.identity)
        xy=[[0.,.2*i] for i in range(1,11)]
        geometry=[[0.,.2*i] for i in range(1,61)]
        bounds=[[[0.,factor*i] for i in range(1,11)] for factor in (.15,.25)]
        self.tracks=[dict(source=source,id=index,label=0,xy=[[5.,3.]]*11,
                          sigma=[.5]*11,extent=[.5,.3],yaw=0.,confidence=.9,
                          predictor='perception_cv',age=0.)
                     for source,index in (('fused',1),('ego',2),('rsu',3))]
        self.chosen=dict(gate='accepted',path='field_progressive_offset_-0.45_d6.0',
                         xy=xy,geometry=geometry,execution_bounds=bounds,speed=1.,
                         native_admissible=False,native_min_clearance=.01,peak=.99,
                         road=dict(ok=True),nominal_road=dict(ok=True),
                         execution_bounds_road=[dict(ok=True),dict(ok=True)])
        self.chosen['kinematic_proof']=dict(ok=True,horizon_steps=10,horizon_s=2.,
            maximum_lateral_acceleration_mps2=0.,lateral_limit_mps2=2.,
            steering_physics_available=True,maximum_steering_ratio=0.,geometry_support_m=12.,
            endpoint_overrun=False,stop_complete_within_horizon=False,maximum_stop_time_s=None)
        brake=copy.deepcopy(self.chosen)
        brake['xy']=[[0.,.1]]*10
        brake['execution_bounds']=[[[0.,.1]]*10,[[0.,.15]]*10]
        brake['kinematic_proof'].update(stop_complete_within_horizon=True,maximum_stop_time_s=.3)
        self.chosen['brake']=brake
        self.recertify()
        self.frames=[dict(step=8,now=1.,level=2,trigger_level=2,original_level=2,active_owned=False,
                          field_built=True,gate='selected',origin='progressive_joint',contract=audit.CONTRACT,
                          ego_extent=[.5,.2],xy=copy.deepcopy(xy),speed=1.,
                          final=self.chosen['path'],tracks=self.tracks,dt=.2,contributors=2,
                          stamps=dict(ego=1.,rsu=.6),candidates=[self.chosen],shift=-.45,
                          plan_ms=1.,sensor_ms=2.,sensor_to_control_ms=3.)]
        self.done=[dict(state='INFERENCE_COMPLETED',step=8)]
        self.timing=[dict(state='DELIVERED',step=8,consume_time=1.,configured_delay=.4,
                          scheduled_release_time=1.,sensors=[dict(source_time=.6,aoi_s=.4)])]
        self.controls=[dict(step=8,frame=108,provider='METHOD',computed_provider='METHOD',
                            returned_controls=[dict(steer=.1,throttle=.2,brake=0.,reverse=False)])]
        self.speed=[dict(step=8,decision=dict(level=2,planner_dt=.2),ego_speed=1.,command_speed_mps=1.,
                         input_waypoints=[[x,-y] for x,y in xy])]
        self.navigation=[dict(step=8,authority='SELECTED_LATERAL',applied_steer=.1,
                              nominal_steer=.05,throttle=.2,brake=0.,longitudinal_unchanged=True)]
        self.predictions=[dict(context=dict(step=8,frame=108,ego_pose=dict(x=0.,y=0.,yaw=0.),
                                           future_dt=.2,horizon_steps=10),predictions=[dict(track_id=1,label=0,
            positions=[[5.,3.]]*10,sigma=[.5]*10,confidence=.9,source='perception_cv',metadata=dict(speed=0.))])]
        self.scene=[dict(frame=108,t=1.,ego=dict(x=0.,y=0.,yaw=0.,ex=.5,ey=.2,
            speed=1.,transform=dict(x=0.,y=0.,yaw=0.)))]
        self.process=dict(status='EXITED',returncode=0,command=['bash',str(self.folder/'eval_research.sh')])

    def recertify(self,extent=None):
        field=self.Field(self.tracks,.2)
        if extent is None:extent=self.frames[0]['ego_extent'] if hasattr(self,'frames') else [.5,.2]
        for item in (self.chosen,self.chosen['brake']):
            item['contact']=self.loader(field,audit._candidate(item),.2,extent)
            assert item['contact']['ok'],item['contact']

    def run(self):
        def write(name,rows):
            (self.folder/name).write_text(''.join(json.dumps(row)+'\n' for row in rows))
        for name,rows in (('field_frames.jsonl',self.frames),('M2_C1_navigation_control.jsonl',self.navigation),
                          ('M2_C1_perception.jsonl',self.predictions),('M2_C1_model_loads.jsonl',self.models),
                          ('M2_C1_scene.jsonl',self.scene)):
            write(name,rows)
        (self.folder/'evaluator_process.json').write_text(json.dumps(self.process))
        return audit.verify(copy.deepcopy(self.result),self.folder,self.identity,self.done,
                            self.timing,self.controls,self.speed)

    def append(self, gate='selected', original=3):
        row=copy.deepcopy(self.frames[-1])
        row.update(step=12,now=1.2,original_level=original,active_owned=True,gate=gate,
                   stamps=dict(ego=1.2,rsu=.8))
        self.frames.append(row)
        self.done.append(dict(state='INFERENCE_COMPLETED',step=12))
        packet=copy.deepcopy(self.timing[-1]);packet.update(step=12,consume_time=1.2,scheduled_release_time=1.2)
        packet['sensors']=[dict(source_time=.8,aoi_s=.4)];self.timing.append(packet)
        control=copy.deepcopy(self.controls[-1]);control.update(step=12,frame=112);self.controls.append(control)
        speed=copy.deepcopy(self.speed[-1]);speed['step']=12;self.speed.append(speed)
        nav=copy.deepcopy(self.navigation[-1]);nav['step']=12;self.navigation.append(nav)
        pred=copy.deepcopy(self.predictions[-1]);pred['context'].update(step=12,frame=112,ego_pose=dict(x=0.,y=.2,yaw=0.));self.predictions.append(pred)
        observed=copy.deepcopy(self.scene[-1]);observed.update(frame=112,t=1.2)
        observed['ego'].update(x=0.,y=.2,yaw=0.)
        observed['ego']['transform']=dict(x=0.,y=.2,yaw=0.);self.scene.append(observed)
        return row,control,speed,nav

    def executed(self):
        self.identity['braking_source']='executed_steer_hold_v1'
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/tracking.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/tracking.py'))
        self.identity['sha256']['l2_field/tracking.py']=audit._digest(self.folder/'l2_field/tracking.py')
        self.chosen['backup_advisory']=True
        row=self.frames[0]
        row.update(physical_ego_extent=[.5,.2],ego_extent=[.55,.25],tracking=dict(bound_m=.05))
        prior=copy.deepcopy(self.controls[0]);prior.update(step=7,frame=107,provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
        prior['returned_controls'][0]['steer']=-.02
        self.controls.insert(0,prior)
        brake=self.chosen['brake'];brake.update(path='keep+emergency_stop',speed=0.)
        brake['backup_control']=dict(steer=-.02,brake=1.,throttle=0.)
        scale=.982
        curvature=__import__('math').tan(-.02*.65*scale)/2.7
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='executed_steer_hold_v1',native_method='manager._emergency_stop_candidate',
            steering_source='actor.get_control().steer',steer_source='actor.get_control().steer',
            prior_applied_steer=-.02,curvature=curvature,
            mapping_source='NAV_PP_V1/v2x_controller.preview_nominal',
            steering_mapping=dict(source='NAV_PP_V1/v2x_controller.preview_nominal',
                wheelbase_m=2.7,maximum_steer_angle_rad=.65,steering_curve_kmh=[[0.,1.],[100.,.5]],
                ego_speed_mps=1.,curve_query_kmh=3.6,steering_scale=scale,
                normalized_steer=-.02,curvature_inv_m=curvature))
        self.refresh_tracking()
        return brake

    def refresh_tracking(self):
        module=audit._verified_module(self.folder/'l2_field/tracking.py',
            self.identity['sha256']['l2_field/tracking.py'],'test_tracking_fixture')
        envelope=module.TrackingEnvelope([.5,.2]);previous=None
        contexts={r['context']['step']:r['context'] for r in self.predictions}
        controls={r['step']:r for r in self.controls}
        for row in self.frames:
            pose=contexts[row['step']]['ego_pose']
            envelope.observe(previous,pose,row['now']);previous=None
            certificate=envelope.certificate(row['now'])
            row.update(physical_ego_extent=[.5,.2],ego_extent=certificate['effective_extent'],tracking=certificate)
            record=None
            if row['gate']=='selected':
                record=next(c for c in row['candidates'] if c.get('gate')=='accepted')
                for candidate in (record,record['brake']):
                    candidate['contact']=self.loader(self.Field(row['tracks'],.2),audit._candidate(candidate),.2,row['ego_extent'])
            elif row['gate']=='field_emergency':record=row.get('emergency_candidate')
            elif row['gate']=='handoff' and row['handoff'].get('execution_source')==audit.NOMINAL_EXECUTION_SOURCE:
                record=row['handoff']['candidate']
                for candidate in (record,record['brake']):
                    candidate['contact']=self.loader(self.Field(row['tracks'],.2),audit._candidate(candidate),.2,row['ego_extent'])
            if record is not None:
                previous=dict(now=row['now'],pose=pose,xy=record['xy'],
                    execution_bounds=record['execution_bounds'],geometry=record['geometry'],
                    physical_extent=[.5,.2],dt=.2,step=row['step'],frame=controls[row['step']]['frame'],
                    source='executed_progressive_'+row['gate'],contract=audit.CONTRACT)

    def geometric(self):
        """Truthful new controller evidence with separate physics provenance."""
        brake=self.executed()
        self.frames[0]['emergency_candidate']=copy.deepcopy(brake)
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/execution_control.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/execution_control.py'))
        (self.folder/'navigation_control.py').write_text('# staged shared navigation controller\n')
        for name in ('l2_field/execution_control.py','navigation_control.py'):
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        self.identity['execution_controller']=audit.EXECUTION_CONTROLLER
        self.execution=audit._verified_module(self.folder/'l2_field/execution_control.py',
            self.identity['sha256']['l2_field/execution_control.py'],'test_execution_fixture')
        physics=dict(wheelbase_m=2.7,maximum_steer_angle_rad=.65,
                     steering_curve_kmh=[[0.,1.],[100.,.5]])
        self.navigation_identity=dict(version='NAV_PP_V1',
            physics=[physics['wheelbase_m'],physics['maximum_steer_angle_rad'],physics['steering_curve_kmh']])
        (self.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(self.navigation_identity))
        nav=self.navigation[0]
        nav.update(execution_controller=audit.EXECUTION_CONTROLLER,longitudinal_unchanged=False,
                   own_physics=copy.deepcopy(physics),ego_speed=self.speed[0]['ego_speed'],
                   progressive_control=dict(request=dict(version=audit.EXECUTION_CONTROLLER,
                       step=8,selected_step=8,geometry=copy.deepcopy(self.chosen['geometry']),
                       ego_speed_mps=self.speed[0]['ego_speed'],target_speed_mps=self.chosen['speed'],
                       hold_s=.2,lookahead_seconds=.6,physics=copy.deepcopy(physics),
                       limits=copy.deepcopy(self.execution.DEFAULT_LIMITS))))
        self.recompute_geometric()
        return nav['progressive_control']['request']

    def recompute_geometric(self):
        """Make forged requests self-consistent to test independent joins."""
        nav=self.navigation[0]
        computed=self.execution.compute_control(nav['progressive_control']['request'])
        nav['progressive_control']['result']=computed
        nav.update(applied_steer=computed['steer'],throttle=computed['throttle'],brake=computed['brake'])
        values={name:computed[name] for name in ('steer','throttle','brake')}
        self.controls[-1]['returned_controls'][0].update(values)
        self.speed[0]['returned_control']=values.copy()

    def immediate(self):
        """Use a real native backup and production slow override as evidence."""
        from test_progressive_backup import ProgressiveBackupTests,backup,fixtures
        self.executed()
        factory=ProgressiveBackupTests();manager=factory.manager()
        manager._current_ego_speed=self.speed[0]['ego_speed']
        candidate=backup.executed_braking_rollout(manager,fixtures.native,factory.actor(-.02))
        brake=self.chosen['brake']
        brake.update(path=candidate.name,xy=candidate.waypoints.tolist(),
            geometry=candidate.path.points.tolist(),
            execution_bounds=[p.tolist() for p in candidate.execution_bounds],
            speed=candidate.command_speed,kinematic_proof=copy.deepcopy(candidate.kinematic_proof),
            backup_control=copy.deepcopy(candidate.backup_control))
        (self.folder/'agent.yaml').write_text(json.dumps(dict(trust_risk=dict(multilevel=dict(
            emergency_deceleration=manager.emergency_deceleration,response_latency=manager.response_latency)))))
        self.identity['sha256']['agent.yaml']=audit._digest(self.folder/'agent.yaml')
        self.refresh_tracking()
        return brake

    def actual_ticks(self,lateral_end=0.):
        """Actual body poses at every held 50ms step after decision 8."""
        for index in range(1,5):
            ego=dict(x=.05*index,y=lateral_end*index/4.,yaw=0.,ex=.5,ey=.2,speed=1.)
            ego['transform']={key:ego[key] for key in ('x','y','yaw')}
            self.scene.append(dict(frame=108+index,t=1.+.05*index,ego=ego))
            held=copy.deepcopy(self.controls[-1])
            held.update(step=8+index,frame=108+index,provider='HELD_PREVIOUS',
                        computed_provider='HELD_PREVIOUS')
            self.controls.append(held)

    def nominal_handoff(self):
        from test_progressive_handoff import NominalExecutionTests,nominal_execution_candidate,native
        self.geometric()
        row,control,speed,nav=self.append(gate='handoff',original=0)
        self.predictions[-1]['context']['ego_pose']=dict(x=.2,y=0.,yaw=0.)
        self.scene[-1]['ego'].update(x=.2,y=0.,yaw=0.,transform=dict(x=.2,y=0.,yaw=0.))
        for index in range(1,4):
            pose=dict(x=.05*index,y=0.,yaw=0.)
            self.scene.append(dict(frame=108+index,t=1.+.05*index,
                ego=dict(pose,ex=.5,ey=.2,speed=1.,transform=pose.copy())))
            held=copy.deepcopy(self.controls[1]);held.update(step=8+index,frame=108+index,
                provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
            self.controls.append(held)
        self.controls.sort(key=lambda r:r['step'])
        manager,_=NominalExecutionTests().fixture(curvature=.07,speed=1.,target=1.)
        physics=self.navigation[0]['own_physics'];curve=physics['steering_curve_kmh']
        manager._progressive_execution_physics=(physics['wheelbase_m'],physics['maximum_steer_angle_rad'],curve)
        scale=float(np.interp(3.6,[p[0] for p in curve],[p[1] for p in curve]))
        manager._nominal_steer=__import__('math').atan(physics['wheelbase_m']*manager._nominal_curvature)/(physics['maximum_steer_angle_rad']*scale)
        path=native.PathCandidate('keep',native.curvature_path(np.linspace(1.,10.,10),manager._nominal_curvature))
        path.nominal_speed=1.
        selected=manager._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        candidate=nominal_execution_candidate(manager,native,selected,manager._current_ego_actor)
        assert candidate is not None
        item=copy.deepcopy(self.chosen)
        item.update(path=candidate.name,xy=candidate.waypoints.tolist(),geometry=candidate.path.points.tolist(),
            execution_bounds=[p.tolist() for p in candidate.execution_bounds],speed=candidate.command_speed,
            kinematic_proof=copy.deepcopy(candidate.kinematic_proof))
        brake=item['brake'];brake['backup_control']['steer']=0.
        brake['kinematic_proof'].update(prior_applied_steer=0.,curvature=0.)
        brake['kinematic_proof']['steering_mapping'].update(normalized_steer=0.,curvature_inv_m=0.)
        row.update(level=0,trigger_level=2,final=selected.name,xy=selected.waypoints.tolist(),
            native=selected.name,native_xy=selected.waypoints.tolist(),native_geometry=selected.path.points.tolist(),
            native_execution_bounds=[p.tolist() for p in selected.execution_bounds],candidates=[])
        row['handoff']=dict(execution_source=audit.NOMINAL_EXECUTION_SOURCE,candidate=item,alignment=dict(ok=True),
            nominal_execution=copy.deepcopy(candidate.nominal_execution_proof),
            actual_selected_execution_bounds=[p.tolist() for p in selected.execution_bounds])
        speed['decision']['level']=0;speed['input_waypoints']=[[x,-y] for x,y in row['xy']]
        nav.pop('execution_controller');nav.pop('progressive_control')
        nav.update(authority='NAV_PP_V1',nominal_steer=manager._nominal_steer,
            executable_nominal_curvature=manager._nominal_curvature,applied_steer=manager._nominal_steer,
            longitudinal_unchanged=True)
        control['returned_controls'][0]['steer']=manager._nominal_steer
        speed['returned_control']={k:control['returned_controls'][0][k] for k in ('steer','throttle','brake')}
        for name in ('handoff.py',):
            source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field'/name
            shutil.copyfile(str(source),str(self.folder/'l2_field'/name))
            self.identity['sha256']['l2_field/'+name]=audit._digest(self.folder/'l2_field'/name)
        (self.folder/'agent.yaml').write_text(json.dumps(dict(trust_risk=dict(multilevel=dict(
            comfortable_deceleration=manager.comfortable_deceleration,response_latency=manager.response_latency)))))
        self.identity['sha256']['agent.yaml']=audit._digest(self.folder/'agent.yaml')
        self.refresh_tracking()
        return row,item,nav,control,speed

    def public_reference(self):
        row=self.frames[0]
        row.update(published_reference=[[0.,.5],[0.,1.]],
            reference=[[0.,.5],[0.,1.],[0.,1.25],[0.,1.5]],
            terminal_map_support=dict(method='unique_nonjunction_public_lane_endpoint_continuation_v1',
                extended=True,reason='public_lane_ended',remaining_m=1.,projected_remaining_m=1.,
                trigger_remaining_m=16.,maximum_extension_m=15.,step_m=.25,extension_arc_m=.5,
                published_endpoint_world=[1.,0.,0.],appended_world=[[1.25,0.],[1.5,0.]],
                waypoint_lane_keys=[[34,0,-3],[34,0,-3]],anchor_lane_key=[34,0,-3],
                reference_endpoint_error_m=0.,reference_endpoint_direction_dot=1.,
                anchor_error_m=0.,anchor_direction_dot=1.,
                inputs='published_world_route_own_transform_public_map_only',
                scope='spatial_map_support_not_new_navigation_or_prediction_horizon'))
        (self.folder/'navigation_route.json').write_text(json.dumps(dict(route=[
            dict(x=0.,y=0.,z=0.),dict(x=1.,y=0.,z=0.)])))
        source=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field/public_map_reference.py'
        shutil.copyfile(str(source),str(self.folder/'l2_field/public_map_reference.py'))
        for name in ('navigation_route.json','l2_field/public_map_reference.py'):
            self.identity['sha256'][name]=audit._digest(self.folder/name)
        return row


class ProgressiveAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.evidence=Evidence(self.temp.name)

    def assert_failed(self, result, key):
        self.assertFalse(result['checks'][key],result)

    def test_continuous_certificate_accepts_truthful_native_rejection_without_old_thresholds(self):
        result=self.evidence.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['selected_native_admissible_false'],1)
        self.assertFalse(self.evidence.chosen['native_admissible'])
        self.assertEqual(self.evidence.chosen['peak'],.99)

    def test_self_reported_contact_ok_does_not_hide_a_new_collision(self):
        e=self.evidence
        for track in e.tracks:track['xy']=[[0.,1.]]*11
        e.predictions[0]['predictions'][0]['positions']=[[0.,1.]]*10
        result=e.run()
        self.assertTrue(result['checks']['exact_fused_forecasts'])
        self.assert_failed(result,'continuous_contact_rebuilt')

    def test_brake_fast_bound_and_unsupported_geometry_are_independently_rebuilt(self):
        e=self.evidence
        e.chosen['brake']['execution_bounds'][1][4]=[5.,3.]
        self.assert_failed(e.run(),'brake_contact_rebuilt')
        e.chosen['brake']['execution_bounds'][1][4]=[0.,.15]
        e.chosen['geometry']=[[1.,i*.2] for i in range(1,61)]
        self.assert_failed(e.run(),'continuous_contact_rebuilt')

    def test_scalar_ok_is_not_enough_and_recorded_proof_tampering_fails(self):
        e=self.evidence
        e.chosen['contact']['intervals_checked']+=1
        self.assert_failed(e.run(),'continuous_contact_rebuilt')

    def test_controller_speed_level_and_actual_navigation_application_must_match(self):
        e=self.evidence
        e.speed[0]['command_speed_mps']=2.
        self.assert_failed(e.run(),'controls')
        e.speed[0]['command_speed_mps']=1.
        e.speed[0]['decision']['level']=3
        self.assert_failed(e.run(),'controls')
        e.speed[0]['decision']['level']=2
        e.controls[0]['returned_controls'][0]['steer']=.2
        self.assert_failed(e.run(),'controls')

    def test_delivered_rsu_clock_and_original_fused_prediction_cannot_be_relabelled(self):
        e=self.evidence
        e.frames[0]['stamps']['rsu']=.7
        self.assert_failed(e.run(),'rsu_clock')
        e.frames[0]['stamps']['rsu']=.6
        e.tracks[0]['xy'][4]=[5.,4.]
        self.assert_failed(e.run(),'exact_fused_forecasts')

    def test_staged_source_and_actual_model_file_tampering_are_rejected(self):
        e=self.evidence
        (e.folder/'l2_field/contact.py').write_text('# forged always-clear contact\n')
        self.assert_failed(e.run(),'staged_identity')
        self.assert_failed(e.run(),'continuous_contact_rebuilt')
        Path(e.models[0]['path']).write_bytes(b'changed')
        self.assert_failed(e.run(),'loads_observed')

    def test_first_l0_cannot_masquerade_as_existing_field_ownership(self):
        e=self.evidence
        e.frames[0].update(original_level=0,active_owned=True)
        self.assert_failed(e.run(),'gate')

    def test_owned_l3_can_continue_but_new_nominal_handoff_requires_its_own_proofs(self):
        e=self.evidence
        row,control,speed,nav=e.append(original=3)
        self.assertTrue(all(e.run()['checks'].values()))
        row.update(gate='handoff',original_level=0,level=0,final='keep+cruise')
        item=copy.deepcopy(row['candidates'][0]);item['path']='keep+cruise'
        row['handoff']=dict(candidate=item,alignment=dict(ok=True),
                            actual_selected_execution_bounds=copy.deepcopy(item['execution_bounds']))
        speed['decision']['level']=0;nav['authority']='NAV_PP_V1'
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['handoffs'],1)
        row['handoff']['candidate']['brake']['execution_bounds'][1][5]=[5.,3.]
        self.assert_failed(e.run(),'brake_contact_rebuilt')

    def test_nominal_controller_path_road_is_a_hard_moving_requirement(self):
        e=self.evidence
        e.chosen['nominal_road']['ok']=False
        self.assert_failed(e.run(),'selected_road_checks')

    def test_advisory_native_backup_collision_is_truthful_and_not_a_moving_veto(self):
        e=self.evidence
        e.chosen['backup_advisory']=True
        brake=e.chosen['brake']
        brake['xy']=[[.5*i,.3*i] for i in range(1,11)]
        brake['geometry']=copy.deepcopy(brake['xy'])
        brake['execution_bounds']=[copy.deepcopy(brake['xy']),copy.deepcopy(brake['xy'])]
        brake['contact']=e.loader(e.Field(e.tracks,.2),audit._candidate(brake),.2,[.5,.2])
        self.assertFalse(brake['contact']['ok'])
        brake['kinematic_proof']['ok']=False
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='manager._emergency_stop_candidate',steering_source='manager._nominal_steer')
        brake.update(path='keep+emergency_stop',speed=0.)
        brake['road']['ok']=False;brake['nominal_road']['ok']=False
        brake['execution_bounds_road'][1]['ok']=False
        brake['backup_control']=dict(steer=.05,brake=1.,throttle=0.)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['advisory_backup_contact_false'],1)
        self.assertFalse(brake['contact']['ok'])
        brake['contact']['ok']=True
        self.assert_failed(e.run(),'brake_contact_rebuilt')

    def test_advisory_backup_cannot_relax_moving_contact_dynamics_or_steering_log(self):
        e=self.evidence
        e.chosen['backup_advisory']=True
        brake=e.chosen['brake']
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='manager._emergency_stop_candidate',steering_source='manager._nominal_steer')
        brake.update(path='keep+emergency_stop',speed=0.)
        brake['backup_control']=dict(steer=.5,brake=1.,throttle=0.)
        self.assert_failed(e.run(),'backup_control_record')
        brake['backup_control']['steer']=.05
        e.chosen['kinematic_proof']['ok']=False
        self.assert_failed(e.run(),'progressive_kinematics')
        e.chosen['kinematic_proof']['ok']=True
        for track in e.tracks:track['xy']=[[0.,1.]]*11
        e.predictions[0]['predictions'][0]['positions']=[[0.,1.]]*10
        self.assert_failed(e.run(),'continuous_contact_rebuilt')

    def test_first_l2_without_a_solution_must_really_apply_emergency_braking(self):
        e=self.evidence
        row=e.frames[0]
        row.update(field_built=False,gate='field_emergency',level=3,speed=0.,
                   xy=copy.deepcopy(e.chosen['brake']['xy']))
        speed=e.speed[0];speed.update(command_speed_mps=0.,
                                    input_waypoints=[[x,-y] for x,y in row['xy']])
        speed['decision']['level']=3
        e.controls[0]['returned_controls'][0].update(throttle=0.,brake=1.,steer=.05)
        e.navigation[0].update(throttle=0.,brake=1.,applied_steer=.05,authority='NOMINAL_BRAKE')
        self.assertTrue(all(e.run()['checks'].values()))
        e.controls[0]['returned_controls'][0]['steer']=.2
        e.navigation[0]['applied_steer']=.2
        result=e.run()
        self.assertTrue(result['checks']['controls'])
        self.assert_failed(result,'field_emergency_brake')
        row.update(gate='inactive',level=2,trigger_level=2)
        self.assert_failed(e.run(),'gate')

    def test_advisory_backup_source_cannot_be_a_different_selected_path_stop(self):
        e=self.evidence
        e.chosen['backup_advisory']=True
        brake=e.chosen['brake']
        brake['kinematic_proof'].update(contract='native_braking_rollout_v1',diagnostic_only=True,
            source='manager._emergency_stop_candidate',steering_source='manager._nominal_steer')
        brake.update(path='keep+emergency_stop',speed=0.)
        brake['backup_control']=dict(steer=.05,brake=1.,throttle=0.)
        self.assertTrue(all(e.run()['checks'].values()))
        brake['kinematic_proof']['source']='stop_on_new_lateral_path'
        self.assert_failed(e.run(),'backup_control_record')

    def test_handoff_must_use_actual_keep_cruise_name_and_both_execution_bounds(self):
        e=self.evidence
        row,control,speed,nav=e.append(gate='handoff',original=0)
        row.update(level=0,final='keep+cruise')
        item=copy.deepcopy(row['candidates'][0]);item['path']='keep+cruise'
        row['handoff']=dict(candidate=item,alignment=dict(ok=True),
                            actual_selected_execution_bounds=copy.deepcopy(item['execution_bounds']))
        speed['decision']['level']=0;nav['authority']='NAV_PP_V1'
        self.assertTrue(all(e.run()['checks'].values()))
        row['handoff']['actual_selected_execution_bounds'][1][4][1]+=.1
        self.assert_failed(e.run(),'handoff_control_chain')
        row['handoff']['actual_selected_execution_bounds']=copy.deepcopy(item['execution_bounds'])
        row['final']=item['path']='field_fake_nominal'
        self.assert_failed(e.run(),'handoff_control_chain')

    def test_invalid_input_can_apply_real_l3_without_fabricating_a_clear_contact_proof(self):
        e=self.evidence
        row,control,speed,nav=e.append(gate='field_emergency',original=3)
        row.update(field_built=False,level=3,speed=0.,xy=copy.deepcopy(e.chosen['brake']['xy']))
        speed.update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        speed['decision']['level']=3
        control['returned_controls'][0].update(brake=1.,throttle=0.,steer=.05)
        nav.update(brake=1.,throttle=0.,applied_steer=.05,authority='NOMINAL_BRAKE')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['selected'],1)
        control['returned_controls'][0]['throttle']=.1
        self.assert_failed(e.run(),'field_emergency_brake')

    def test_duplicate_steps_missing_bounds_and_unknown_output_gate_fail_closed(self):
        e=self.evidence
        e.frames.append(copy.deepcopy(e.frames[0]))
        self.assert_failed(e.run(),'progressive_records_valid')
        e.frames.pop()
        del e.chosen['execution_bounds']
        self.assert_failed(e.run(),'continuous_contact_rebuilt')
        e.frames[0]['gate']='arbitrary_unchecked_motion'
        self.assert_failed(e.run(),'gate')

    def test_road_and_new_physical_feasibility_remain_required(self):
        e=self.evidence
        e.chosen['brake']['execution_bounds_road'][1]['ok']=False
        self.assert_failed(e.run(),'selected_road_checks')
        e.chosen['brake']['kinematic_proof']['maximum_stop_time_s']=2.2
        self.assert_failed(e.run(),'progressive_kinematics')

    def test_held_actual_control_cannot_silently_change_between_decisions(self):
        e=self.evidence
        held=copy.deepcopy(e.controls[0]);held.update(step=9,frame=109,provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
        e.controls.append(held)
        self.assertTrue(e.run()['checks']['controls'])
        held['returned_controls'][0]['brake']=1.
        self.assert_failed(e.run(),'controls')

    def test_executed_backup_is_bound_to_previous_actual_held_control_not_nominal_route(self):
        e=self.evidence
        e.executed()
        e.navigation[0]['nominal_steer']=.8
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        e.controls[0]['returned_controls'][0]['steer']=.8
        self.assert_failed(e.run(),'backup_control_record')

    def test_executed_backup_curvature_and_prior_control_provenance_are_checked(self):
        e=self.evidence;brake=e.executed()
        brake['kinematic_proof']['curvature']+=.1
        self.assert_failed(e.run(),'backup_control_record')
        brake['kinematic_proof']['curvature']=brake['kinematic_proof']['steering_mapping']['curvature_inv_m']
        e.controls[0]['frame']=106
        self.assert_failed(e.run(),'backup_control_record')

    def test_tracking_tube_cannot_shrink_actual_body_or_disagree_with_effective_footprint(self):
        e=self.evidence;e.executed()
        e.frames[0]['tracking']['bound_m']=.04
        self.assert_failed(e.run(),'tracking_envelope')
        e.frames[0]['tracking']['bound_m']=.05
        e.frames[0]['physical_ego_extent']=[.4,.2]
        e.frames[0]['ego_extent']=[.45,.25]
        self.assert_failed(e.run(),'tracking_envelope')
        e.frames[0]['physical_ego_extent']=[.5,.2]
        self.assert_failed(e.run(),'tracking_envelope')

    def test_executed_emergency_rebuilds_false_contact_and_uses_that_same_brake_steer(self):
        e=self.evidence;brake=e.executed();row=e.frames[0]
        for track in e.tracks:track['xy']=[[0.,.1]]*11
        e.predictions[0]['predictions'][0]['positions']=[[0.,.1]]*10
        brake['contact']=e.loader(e.Field(e.tracks,.2),audit._candidate(brake),.2,row['ego_extent'])
        self.assertFalse(brake['contact']['ok'])
        row.update(gate='field_emergency',level=3,speed=0.,final='keep+emergency_stop',
                   emergency_candidate=brake,xy=copy.deepcopy(brake['xy']),candidates=[])
        e.speed[0].update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        e.speed[0]['decision']['level']=3
        e.controls[1]['returned_controls'][0].update(steer=-.02,brake=1.,throttle=0.)
        e.navigation[0].update(applied_steer=-.02,brake=1.,throttle=0.,nominal_steer=.8)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['emergency_contact_false'],1)
        brake['contact']['ok']=True
        self.assert_failed(e.run(),'emergency_contact_rebuilt')
        brake['contact']['ok']=False
        e.controls[1]['returned_controls'][0]['steer']=.8;e.navigation[0]['applied_steer']=.8
        self.assert_failed(e.run(),'field_emergency_brake')

    def test_proof_clock_must_match_actual_predictor_and_planner_clocks(self):
        e=self.evidence;e.executed()
        e.predictions[0]['context']['future_dt']=.1
        self.assert_failed(e.run(),'forecast_clock')

    def test_executed_mode_cannot_silently_use_legacy_emergency_without_its_certificate(self):
        e=self.evidence;brake=e.executed();row=e.frames[0]
        row.update(gate='field_emergency',level=3,speed=0.,final='keep+emergency_stop',
                   xy=copy.deepcopy(brake['xy']),candidates=[])
        e.speed[0].update(command_speed_mps=0.,input_waypoints=[[x,-y] for x,y in row['xy']])
        e.speed[0]['decision']['level']=3
        e.controls[1]['returned_controls'][0].update(steer=.05,brake=1.,throttle=0.)
        e.navigation[0].update(applied_steer=.05,brake=1.,throttle=0.)
        self.assertTrue(e.run()['checks']['controls'])
        self.assert_failed(e.run(),'field_emergency_brake')

    def test_tracking_samples_hull_corner_residual_and_history_bound_are_independently_replayed(self):
        e=self.evidence;e.executed()
        row,control,speed,nav=e.append(gate='inactive',original=0)
        row.update(field_built=False,level=0,trigger_level=0,active_owned=False)
        speed['decision']['level']=0;nav['authority']='NAV_PP_V1'
        e.refresh_tracking()
        self.assertEqual(len(row['tracking']['samples']),1)
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertTrue(result['progressive']['tracking_samples_independently_rebuilt'])
        row['tracking']['samples'][0]['predicted_tube_hull_local'][0][0]+=.1
        self.assert_failed(e.run(),'tracking_samples_rebuilt')
        e.refresh_tracking()
        row['tracking']['samples']=[]
        self.assert_failed(e.run(),'tracking_samples_rebuilt')

    def test_tracking_pose_must_match_same_frame_scene_not_an_invented_straight_motion(self):
        e=self.evidence;e.executed()
        e.predictions[0]['context']['ego_pose']['x']=.4
        self.assert_failed(e.run(),'tracking_samples_rebuilt')

    def test_only_the_first_tracking_frame_can_be_exempt_from_scene_coobservation(self):
        e=self.evidence;e.executed()
        e.scene=[]
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['tracking_replay']['unobserved_bootstrap_steps'],[8])

    def test_signed_negative_stop_jitter_uses_actual_nav_max_zero_speed_mapping(self):
        e=self.evidence;brake=e.executed()
        raw=-.00018349821973053572
        e.speed[0]['ego_speed']=raw
        mapping=brake['kinematic_proof']['steering_mapping']
        mapping.update(raw_ego_speed_mps=raw,speed_mapping='max(0, raw_ego_speed_mps)',
                       ego_speed_mps=0.,curve_query_kmh=0.,steering_scale=1.)
        curvature=__import__('math').tan(-.02*.65)/2.7
        mapping['curvature_inv_m']=curvature;brake['kinematic_proof']['curvature']=curvature
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(e.speed[0]['ego_speed'],raw)
        mapping['raw_ego_speed_mps']=0.
        self.assert_failed(e.run(),'backup_control_record')

    def test_nonfinite_signed_speed_is_not_hidden_by_clamping(self):
        e=self.evidence;brake=e.executed()
        mapping=brake['kinematic_proof']['steering_mapping']
        mapping.update(raw_ego_speed_mps=float('nan'),speed_mapping='max(0, raw_ego_speed_mps)')
        self.assert_failed(e.run(),'backup_control_record')

    def test_geometric_controller_is_rebuilt_and_bound_to_actual_application(self):
        e=self.evidence;e.geometric()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(result['progressive']['execution_controller'],audit.EXECUTION_CONTROLLER)
        self.assertEqual(len(result['progressive']['execution_control_rebuilt']),1)
        e.navigation[0]['progressive_control']['result']['proof']['geometry_sha256']='forged'
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_self_consistent_geometric_request_cannot_change_certified_geometry(self):
        e=self.evidence;request=e.geometric()
        request['geometry'][12][0]=.04
        e.recompute_geometric()
        self.assertTrue(e.run()['checks']['controls'])
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_self_consistent_geometric_request_cannot_change_current_step_or_speed(self):
        for mutation in ('step','ego_speed_mps','target_speed_mps'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);request=e.geometric()
                if mutation=='step':request.update(step=12,selected_step=12)
                else:request[mutation]=2.
                e.recompute_geometric()
                self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_geometric_request_physics_must_match_installed_identity_and_current_rollout(self):
        e=self.evidence;request=e.geometric()
        request['physics']['wheelbase_m']=3.
        e.recompute_geometric()
        self.assert_failed(e.run(),'execution_control_rebuilt')
        e.navigation[0]['own_physics']['wheelbase_m']=3.
        e.navigation_identity['physics'][0]=3.
        (e.folder/'M2_C1_navigation_control.identity.json').write_text(json.dumps(e.navigation_identity))
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_geometric_controller_source_and_longitudinal_authority_are_required(self):
        e=self.evidence;e.geometric()
        e.navigation[0]['longitudinal_unchanged']=True
        self.assert_failed(e.run(),'controls')
        self.assert_failed(e.run(),'execution_control_rebuilt')
        e.navigation[0]['longitudinal_unchanged']=False
        (e.folder/'l2_field/execution_control.py').write_text('# forged execution controller\n')
        self.assert_failed(e.run(),'staged_identity')
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_geometric_control_cannot_skip_speed_probe_or_apply_reverse(self):
        e=self.evidence;e.geometric()
        e.speed[0]['returned_control']['throttle']=.3
        self.assert_failed(e.run(),'execution_control_rebuilt')
        e.recompute_geometric()
        e.controls[-1]['returned_controls'][0]['reverse']=True
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_new_control_marker_cannot_be_used_in_legacy_policy(self):
        e=self.evidence;e.geometric()
        e.identity.pop('execution_controller')
        self.assert_failed(e.run(),'controls')

    def test_new_control_request_cannot_change_frozen_limits_or_lookahead(self):
        e=self.evidence;request=e.geometric()
        request['limits']['max_throttle']=.75
        self.assert_failed(e.run(),'execution_control_rebuilt')
        request['limits']=copy.deepcopy(e.execution.DEFAULT_LIMITS)
        request['lookahead_seconds']=1.
        self.assert_failed(e.run(),'execution_control_rebuilt')

    def test_immediate_brake_formula_native_geometry_nominal_and_fast_are_rebuilt(self):
        e=self.evidence;e.immediate()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        self.assertEqual(len(result['progressive']['immediate_brake_bounds']),1)
        self.assertTrue(result['progressive']['immediate_brake_bounds'][0]['native_geometry_nominal_fast_rebuilt'])

    def test_immediate_brake_metadata_tampering_is_not_hidden_by_contact_success(self):
        for key,value in (('deceleration_mps2',12.),('latency_s',.2),('target_speed_mps',.3),
                          ('ego_speed_mps',2.),('nominal_unchanged',False),('native_metrics_recomputed',True)):
            with self.subTest(key=key):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);brake=e.immediate()
                brake['kinematic_proof']['slow_execution_override'][key]=value
                result=e.run()
                self.assertTrue(result['checks']['brake_contact_rebuilt'])
                self.assert_failed(result,'immediate_brake_bound_rebuilt')

    def test_original_slow_provenance_cannot_be_invented(self):
        e=self.evidence;brake=e.immediate()
        brake['kinematic_proof']['slow_execution_override']['native_slow_xy'][0][1]+=.1
        self.assert_failed(e.run(),'immediate_brake_bound_rebuilt')

    def test_changing_native_nominal_fast_or_geometry_fails_even_after_recertification(self):
        for target in ('xy','fast','geometry','slow'):
            with self.subTest(target=target):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);brake=e.immediate()
                if target=='xy':brake['xy'][4][1]+=.01
                elif target=='fast':brake['execution_bounds'][1][4][1]+=.01
                elif target=='slow':brake['execution_bounds'][0][4][1]+=.01
                else:brake['geometry'][-1][1]+=.01
                e.refresh_tracking()
                result=e.run()
                self.assertTrue(result['checks']['brake_contact_rebuilt'])
                self.assert_failed(result,'immediate_brake_bound_rebuilt')

    def test_immediate_brake_requires_fixed_actual_config_and_preserved_diagnostic(self):
        e=self.evidence;brake=e.immediate()
        e.identity['sha256'].pop('agent.yaml')
        self.assert_failed(e.run(),'immediate_brake_bound_rebuilt')
        e.identity['sha256']['agent.yaml']=audit._digest(e.folder/'agent.yaml')
        brake['kinematic_proof']['native_method']='invented_stop'
        self.assert_failed(e.run(),'immediate_brake_bound_rebuilt')

    def test_prior_execution_tube_checks_actual_body_at_every_held_tick(self):
        e=self.evidence;e.geometric();e.actual_ticks()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result)
        record=result['progressive']['prior_execution_tube']
        self.assertTrue(record['required'])
        self.assertEqual(record['checked_ticks'],4)
        self.assertEqual(record['violations'],[])
        self.assertEqual(record['intervals'][0]['bound_at_decision_m'],.05)

    def test_mid_interval_body_departure_fails_even_when_decision_poses_are_aligned(self):
        e=self.evidence;e.geometric();e.actual_ticks()
        # Leave the previously certified tube only between planning instants.
        e.scene[2]['ego']['y']=.3
        e.scene[2]['ego']['transform']['y']=.3
        result=e.run()
        self.assertTrue(result['checks']['tracking_samples_rebuilt'])
        self.assert_failed(result,'prior_execution_tube')
        record=result['progressive']['prior_execution_tube']
        self.assertEqual(record['checked_ticks'],4)
        self.assertEqual(record['violations'][0]['actual_frame'],110)
        self.assertGreater(record['violations'][0]['outside_m'],.24)

    def test_prior_execution_tube_rejects_missing_tick_or_changed_sampling_clock(self):
        e=self.evidence;e.geometric();e.actual_ticks()
        original=copy.deepcopy(e.scene)
        e.scene=[r for r in e.scene if r['frame']!=110]
        self.assert_failed(e.run(),'prior_execution_tube')
        e.scene=original;e.scene[2]['t']+=.01
        self.assert_failed(e.run(),'prior_execution_tube')

    def test_a_later_larger_tracking_bound_does_not_retroactively_approve_execution(self):
        e=self.evidence;e.geometric()
        row,control,speed,nav=e.append(original=2)
        e.predictions[-1]['context']['ego_pose']=dict(x=.2,y=.3,yaw=0.)
        e.scene[-1]['ego'].update(x=.2,y=.3,yaw=0.,transform=dict(x=.2,y=.3,yaw=0.))
        for index in range(1,4):
            pose=dict(x=.05*index,y=.075*index,yaw=0.)
            e.scene.append(dict(frame=108+index,t=1.+.05*index,
                ego=dict(pose,ex=.5,ey=.2,speed=1.,transform=pose.copy())))
            held=copy.deepcopy(e.controls[1]);held.update(step=8+index,frame=108+index,
                provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
            e.controls.append(held)
        e.controls.sort(key=lambda r:r['step'])
        request=nav['progressive_control']['request'];request.update(step=12,selected_step=12)
        computed=e.execution.compute_control(request)
        nav['progressive_control']['result']=computed
        nav.update(applied_steer=computed['steer'],throttle=computed['throttle'],brake=computed['brake'])
        values={key:computed[key] for key in ('steer','throttle','brake')}
        control['returned_controls'][0].update(values);speed['returned_control']=values.copy()
        # The immediately preceding actual steer is now the first new
        # geometric controller's zero steer, rather than fixture's old -.02.
        brake=row['candidates'][0]['brake'];brake['backup_control']['steer']=0.
        origin=brake['kinematic_proof'];origin.update(prior_applied_steer=0.,curvature=0.)
        origin['steering_mapping'].update(normalized_steer=0.,curvature_inv_m=0.)
        e.refresh_tracking()
        self.assertGreater(row['tracking']['bound_m'],.25)
        result=e.run()
        self.assertTrue(result['checks']['tracking_samples_rebuilt'],result['progressive']['errors'])
        self.assertTrue(result['checks']['execution_control_rebuilt'],result['progressive']['errors'])
        self.assert_failed(result,'prior_execution_tube')
        violation=result['progressive']['prior_execution_tube']['violations'][0]
        self.assertEqual(violation['bound_at_decision_m'],.05)
        self.assertEqual(violation['decision_frame'],108)

    def test_actual_nominal_handoff_uses_its_own_nav_curve_and_preserves_raw_input(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        self.assertNotEqual(item['xy'],row['xy'])
        self.assertGreater(len(item['geometry']),len(row['native_geometry']))
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['rebuilt'][-1]['gate'],'handoff')
        self.assertEqual(result['progressive']['handoffs'],1)

    def test_nominal_handoff_cannot_invent_nav_steer_target_or_raw_diagnostics(self):
        for mutation in ('steer','speed','raw','geometry','source'):
            with self.subTest(mutation=mutation):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row,item,nav,control,speed=e.nominal_handoff()
                proof=row['handoff']['nominal_execution']
                if mutation=='steer':proof['nominal_steer']+=.01
                elif mutation=='speed':proof['native_command_speed']+=.1
                elif mutation=='raw':proof['raw_native_bounds'][0][4][1]+=.01
                elif mutation=='geometry':item['geometry'][4][0]+=.001
                else:row['handoff']['execution_source']='unverified_nominal_execution'
                e.refresh_tracking()
                self.assert_failed(e.run(),'handoff_control_chain')

    def test_nominal_handoff_must_bind_actual_returned_nav_steer_and_config(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        control['returned_controls'][0]['steer']+=.01
        self.assert_failed(e.run(),'handoff_control_chain')
        control['returned_controls'][0]['steer']=nav['nominal_steer']
        e.identity['sha256'].pop('agent.yaml')
        self.assert_failed(e.run(),'handoff_control_chain')

    def test_nominal_handoff_uses_native_manager_default_braking_when_yaml_omits_it(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        self.assertEqual(row['handoff']['nominal_execution']['nominal_deceleration_mps2'],2.5)
        config=json.loads((e.folder/'agent.yaml').read_text())
        config['trust_risk']['multilevel'].pop('comfortable_deceleration')
        (e.folder/'agent.yaml').write_text(json.dumps(config))
        e.identity['sha256']['agent.yaml']=audit._digest(e.folder/'agent.yaml')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])

    def test_first_nominal_handoff_window_and_next_inactive_tracking_use_real_nav_model(self):
        e=self.evidence;row,item,nav,control,speed=e.nominal_handoff()
        import math
        k=nav['executable_nominal_curvature']
        for index in range(1,5):
            s=.05*index
            pose=dict(x=.2+math.sin(k*s)/k,y=(1.-math.cos(k*s))/k,yaw=math.degrees(k*s))
            e.scene.append(dict(frame=112+index,t=1.2+.05*index,
                ego=dict(pose,ex=.5,ey=.2,speed=1.,transform=pose.copy())))
            held=copy.deepcopy(control);held.update(step=12+index,frame=112+index,
                provider='HELD_PREVIOUS',computed_provider='HELD_PREVIOUS')
            e.controls.append(held)
        # The next native L0 decision observes and consumes the true handoff
        # rollout once, even though the risk-field planner is now inactive.
        inactive=copy.deepcopy(row)
        inactive.update(step=16,now=1.4,gate='inactive',field_built=False,original_level=0,
            active_owned=False,trigger_level=0,stamps=dict(ego=1.4,rsu=1.),candidates=[],tracks=[])
        inactive.pop('handoff');e.frames.append(inactive)
        e.done.append(dict(state='INFERENCE_COMPLETED',step=16))
        packet=copy.deepcopy(e.timing[-1]);packet.update(step=16,consume_time=1.4,scheduled_release_time=1.4)
        packet['sensors']=[dict(source_time=1.,aoi_s=.4)];e.timing.append(packet)
        extra_speed=copy.deepcopy(speed);extra_speed['step']=16;e.speed.append(extra_speed)
        extra_nav=copy.deepcopy(nav);extra_nav['step']=16;e.navigation.append(extra_nav)
        prediction=copy.deepcopy(e.predictions[-1]);prediction['context'].update(step=16,frame=116,ego_pose=pose)
        e.predictions.append(prediction)
        e.controls[-1].update(provider='METHOD',computed_provider='METHOD')
        e.refresh_tracking()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        self.assertEqual(result['progressive']['prior_execution_tube']['checked_ticks'],8)
        sample=inactive['tracking']['samples'][-1]
        self.assertEqual(sample['source'],'executed_progressive_handoff')
        self.assertEqual(sample['previous_step'],12)
        self.assertNotEqual(item['xy'],row['xy'])

    def test_public_terminal_reference_preserves_goal_prefix_and_shared_coordinates(self):
        e=self.evidence;e.public_reference()
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])
        proof=result['progressive']['public_reference_provenance'][0]
        self.assertTrue(proof['published_goal_unchanged'])
        self.assertTrue(proof['shared_world_to_local_verified'])
        self.assertFalse(proof['independent_map_successor_query'])

    def test_public_reference_goal_prefix_transform_and_lane_provenance_tampering_fails(self):
        for target in ('goal','prefix','transform','lane','distance'):
            with self.subTest(target=target):
                temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
                e=Evidence(temp.name);row=e.public_reference();proof=row['terminal_map_support']
                if target=='goal':proof['published_endpoint_world'][0]+=.1
                elif target=='prefix':row['reference'][0][0]+=.1
                elif target=='transform':row['reference'][-1][0]+=.1
                elif target=='lane':proof['waypoint_lane_keys'].pop()
                else:proof['extension_arc_m']+=.1
                self.assert_failed(e.run(),'public_reference_provenance')

    def test_unextended_reference_cannot_silently_add_points(self):
        e=self.evidence;row=e.public_reference();row['terminal_map_support']['extended']=False
        self.assert_failed(e.run(),'public_reference_provenance')

    def test_reference_direction_proof_promotes_transformed_axes_before_dot_norm(self):
        """P8 step540: a float32 norm spuriously produced a cosine above 1."""
        import carla
        from test_progressive_backup import ProgressiveBackupTests
        from variants.progressive_l2.l2_field.public_map_reference import extend_terminal_reference
        e=self.evidence;row=e.public_reference()
        pose=dict(x=209.9726104736328,y=-60.78666687011719,z=.033410072326660156,
            yaw=-88.41497039794922,pitch=.0008264528587460518,roll=.00013019039761275053)
        transform=carla.Transform(carla.Location(x=pose['x'],y=pose['y'],z=pose['z']),
            carla.Rotation(yaw=pose['yaw'],pitch=pose['pitch'],roll=pose['roll']))
        world=np.array([[210.2,-50.,0.],[210.00369262695312,-74.26788330078125,0.],
            [209.9920196533203,-75.26781463623047,0.]])
        published=np.array([[-.3713425431169183,14.227342869279136],
                            [-.3811606005718272,14.476809344277628]])
        points=[world[-1,:2].tolist(),[209.98910522460938,-75.51777648925781],
                [209.98619079589844,-75.76776123046875]]
        direction=world[-1,:2]-world[-2,:2]
        yaw=__import__('math').degrees(__import__('math').atan2(direction[1],direction[0]))
        waypoints=[]
        for point in points:
            waypoints.append(SimpleNamespace(transform=carla.Transform(carla.Location(x=point[0],y=point[1]),
                carla.Rotation(yaw=yaw)),lane_type=1,is_junction=False,road_id=34,section_id=0,lane_id=-3))
        for index,waypoint in enumerate(waypoints):
            waypoint.next=lambda distance,index=index:waypoints[index+1:index+2]
        road=SimpleNamespace(get_waypoint=lambda location,project_to_road=False:waypoints[0])
        manager=ProgressiveBackupTests().manager()
        reference,proof=extend_terminal_reference(published,world,transform,road,manager._world_to_local)
        self.assertTrue(proof['extended'])
        transformed=manager._world_to_local(world[-2:,:2],transform)
        a=published[-1]-published[-2];b=transformed[-1]-transformed[-2]
        wrong=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        self.assertGreater(wrong,1.+1e-9)
        self.assertLessEqual(proof['reference_endpoint_direction_dot'],1.)
        row.update(published_reference=published.tolist(),reference=reference.tolist(),terminal_map_support=proof)
        e.predictions[0]['context']['ego_pose']=pose
        e.scene[0]['ego'].update(x=pose['x'],y=pose['y'],yaw=pose['yaw'],
            transform={key:pose[key] for key in ('x','y','yaw')})
        (e.folder/'navigation_route.json').write_text(json.dumps(dict(route=[
            dict(x=p[0],y=p[1],z=p[2]) for p in world])))
        e.identity['sha256']['navigation_route.json']=audit._digest(e.folder/'navigation_route.json')
        result=e.run()
        self.assertTrue(all(result['checks'].values()),result['progressive']['errors'])


if __name__=='__main__':
    unittest.main()
