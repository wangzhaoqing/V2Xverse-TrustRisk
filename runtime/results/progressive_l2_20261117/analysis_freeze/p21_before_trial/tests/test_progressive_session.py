"""Native final-arbitration and first-L2 fail-closed integration checks.

No simulator is connected. Native manager/result/control code is exercised
with an empty perception stream and explicitly stubbed margin observations.
"""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from l2_field import test_risk_planner as fixtures
from variants.progressive_l2.l2_field import progressive_staging
from variants.progressive_l2.l2_field import risk_planner as progressive_runtime
from variants.progressive_l2.l2_field import public_map_reference as map_reference
from variants.progressive_l2.l2_field.contact import CONTRACT
from variants.progressive_l2.l2_field.field import OccupancyField
from variants.progressive_l2.l2_field.lattice import generate
from variants.progressive_l2.l2_field.risk_planner import RiskSession
from variants.progressive_l2.l2_field.risk_planner import road_certificate


ROOT = Path(__file__).resolve().parents[2]


class ProgressiveSessionTests(unittest.TestCase):
    def terminal_joint_fixture(self):
        manager,baseline=self.manager_and_candidate()
        shape=np.column_stack((np.zeros(150),np.linspace(.2,30.,150)))
        brake=progressive_runtime.make_candidate(manager,fixtures.native,shape,0.,stop=True)
        self.assertIsNotNone(brake)
        brake.backup_control=dict(steer=0.,throttle=0.,brake=1.)
        pose=NS();road=NS()
        actor=NS(get_transform=lambda:pose,get_world=lambda:NS(get_map=lambda:road),
            get_control=lambda:NS(steer=0.),is_at_traffic_light=lambda:False,get_speed_limit=lambda:28.8)
        manager._current_ego_actor=actor
        manager._current_waypoint_and_transform=Mock(return_value=(road,pose,NS(lane_width=3.5),None))
        session=RiskSession.__new__(RiskSession)
        session.manager=manager;session.module=fixtures.native;session.active=True
        session._map=road;session._effective_extent=(2.58,1.13);session._tracking_certificate=None
        session.frame=dict(roi_bounds=[[-100.,-100.],[100.,100.]])
        session.observe_execution=Mock();session.offsets=Mock(return_value=[0.])
        session.agent=NS(step=4,infer=NS(trust_risk_runtime=[NS(tracker=NS())]))
        # Use the real public Navigation class with a current observation.
        # Its route has genuinely run out under extended_reference's own
        # projection, rather than mocking None without a bound provider.
        path=ROOT/'experiments/trustrisk_main_completion_20261028_r4/methods/navigation_control.py'
        spec=importlib.util.spec_from_file_location('terminal_session_real_public_navigation',str(path))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        mean=np.array([0.,0.]);scale=np.array([111324.60662786,111319.490945])
        gps=[dict(lat=0.,lon=0.),dict(lat=0.,lon=1./scale[1])]
        nav=module.Navigation((np.array([[p['lat'],p['lon']] for p in gps])-mean)*scale)
        nav.observe(np.array([0.,2.]),np.eye(2),4)
        session.agent._tr_recovery_route_path=nav.recovery_path
        session.agent._route_planner=NS(mean=mean,scale=scale)
        session.batch=(4,2);session.streams=NS(dual_fresh=True,stamps=dict(rsu=1.))
        session.last_shift=0.;session.last_speed=0.
        session._published_world_route=[[0.,0.,0.],[0.,1.,0.]]
        route_file=Path(self.directory.name)/'terminal_published_navigation.json'
        route_file.write_text(json.dumps(dict(accepted=True,gps_scope='native_interpolation_public_route',
            route=session._published_world_route,gps_route=gps)))
        environment=patch.dict(progressive_runtime.os.environ,{'TRUSTRISK_NAV_ROUTE':str(route_file)})
        environment.start();self.addCleanup(environment.stop)
        session._terminal_test_route_file=route_file
        recovered=np.column_stack((np.zeros(80),np.linspace(.25,20.,80)))
        provenance=dict(method='terminal_published_route_recovery_v1',attempted=True,recovered=True,
            reason='terminal_public_route_and_unique_map_support',map_extension=dict(
                method='unique_nonjunction_public_lane_endpoint_continuation_v1',extended=True))
        return session,baseline,brake,actor,recovered,provenance

    def test_exhausted_terminal_navigation_builds_full_emergency_chain_without_automatic_handoff(self):
        for original_level in (0,3):
            with self.subTest(original_level=original_level):
                session,baseline,brake,actor,recovered,provenance=self.terminal_joint_fixture()
                field=OccupancyField([],.2)
                with patch.object(map_reference,'recover_terminal_reference',return_value=(recovered,provenance),create=True) as recover, \
                     patch.object(progressive_runtime,'extend_terminal_reference') as extend, \
                     patch.object(progressive_runtime,'executed_braking_rollout',return_value=brake), \
                     patch.object(progressive_runtime,'generate',return_value=[]) as generate_pool, \
                     patch.object(progressive_runtime,'assemble',return_value=field) as assemble, \
                     patch.object(progressive_runtime,'route_alignment',return_value=dict(ok=False,reason='not_aligned')), \
                     patch.object(progressive_runtime,'nominal_execution_candidate') as handoff, \
                     patch.object(fixtures.native,'validate_road',return_value=dict(ok=False,reason='unchanged_native_diagnostic')), \
                     patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True,reason='derived_execution_road')):
                    proposal=session.joint_plan(original_level,'TAKEOVER','emergency_brake',
                        'terminal_navigation_exhausted',baseline,baseline)
                self.assertIsNone(proposal)
                self.assertTrue(session.manager._progressive_must_stop)
                self.assertEqual(session.frame['gate'],'field_emergency')
                self.assertTrue(session.frame['field_built'])
                self.assertNotIn('error',session.frame)
                self.assertEqual(session.frame['original_level'],original_level)
                self.assertTrue(session.frame['active_owned'])
                self.assertEqual(session.frame['published_reference'],[])
                observation=session.frame['terminal_reference_navigation']
                self.assertTrue(observation['provider_bound'])
                self.assertEqual(observation['observed_step'],4)
                self.assertEqual(observation['remaining_m'],0.)
                self.assertIs(session.frame['terminal_reference_recovery'],provenance)
                self.assertIs(session.frame['terminal_map_support'],provenance['map_extension'])
                recover.assert_called_once_with(session._published_world_route,actor.get_transform(),
                    session._map,session.manager._world_to_local)
                extend.assert_not_called();handoff.assert_not_called()
                self.assertIs(generate_pool.call_args[0][2],recovered)
                np.testing.assert_array_equal(assemble.call_args[0][2][1:len(recovered)+1],recovered)
                emergency=session.frame['emergency_candidate']
                self.assertEqual(emergency['speed'],0.)
                self.assertTrue(emergency['contact']['ok'])
                self.assertEqual(emergency['kinematic_proof']['horizon_s'],2.)
                self.assertTrue(emergency['road']['ok'] and emergency['nominal_road']['ok'])
                self.assertTrue(all(r['ok'] for r in emergency['execution_bounds_road']))
                self.assertFalse(emergency['native_road']['ok'])
                self.assertTrue(emergency['driving_surface']['ok'])
                self.assertEqual(emergency['backup_control'],dict(steer=0.,throttle=0.,brake=1.))

    def test_terminal_recovery_loads_fixed_published_route_even_without_current_navigation(self):
        session,_,_,actor,recovered,provenance=self.terminal_joint_fixture()
        del session._published_world_route
        route_file=Path(self.directory.name)/'published.json'
        world=[dict(x=0.,y=0.,z=0.),dict(x=0.,y=1.,z=0.)]
        receipt=json.loads(session._terminal_test_route_file.read_text());receipt['route']=world
        route_file.write_text(json.dumps(receipt))
        original=route_file.read_bytes();data={}
        with patch.dict(progressive_runtime.os.environ,{'TRUSTRISK_NAV_ROUTE':str(route_file)}), \
             patch.object(map_reference,'recover_terminal_reference',return_value=(recovered,provenance),create=True) as recover:
            result=session._planning_reference(actor,data)
        self.assertIs(result,recovered)
        self.assertEqual(recover.call_args[0][0],world)
        self.assertEqual(route_file.read_bytes(),original)

    def test_existing_navigation_uses_original_extension_and_never_terminal_recovery(self):
        session,_,_,actor,reference,_=self.terminal_joint_fixture()
        extended=np.vstack((reference,[[0.,20.25]]));metadata=dict(extended=True,reason='existing_public_endpoint')
        original=reference.copy();data={}
        with patch.object(progressive_runtime,'extended_reference',return_value=reference), \
             patch.object(progressive_runtime,'extend_terminal_reference',return_value=(extended,metadata)) as extend, \
             patch.object(map_reference,'recover_terminal_reference',create=True) as recover:
            self.assertIs(session._planning_reference(actor,data),extended)
        recover.assert_not_called()
        self.assertIs(extend.call_args[0][0],reference)
        np.testing.assert_array_equal(reference,original)
        self.assertEqual(data['published_reference'],reference.tolist())
        self.assertIs(data['terminal_map_support'],metadata)
        self.assertNotIn('terminal_reference_recovery',data)

    def test_missing_or_denied_terminal_support_cannot_supply_an_unproven_reference(self):
        for returned in (None,np.array([[0.,1.]]),np.array([[0.,1.],[0.,2.]])):
            session,_,_,actor,_,_=self.terminal_joint_fixture();data={}
            denial=dict(method='terminal_published_route_recovery_v1',attempted=True,recovered=False,
                        reason='outside_strict_terminal_domain')
            with patch.object(map_reference,'recover_terminal_reference',return_value=(returned,denial),create=True), \
                 patch.object(progressive_runtime,'extend_terminal_reference') as extend:
                with self.assertRaisesRegex(ValueError,'Missing supported public reference'):
                    session._planning_reference(actor,data)
            self.assertIs(data['terminal_reference_recovery'],denial)
            extend.assert_not_called()

    def test_terminal_recovery_rejects_missing_unbound_stale_and_invalid_navigation(self):
        for kind in ('missing','not_callable','unbound','legacy_bound','stale','position','rotation','points','wrong_route'):
            with self.subTest(kind=kind):
                session,_,_,actor,_,_=self.terminal_joint_fixture()
                nav=session.agent._tr_recovery_route_path.__self__
                if kind=='missing':del session.agent._tr_recovery_route_path
                elif kind=='not_callable':session.agent._tr_recovery_route_path=None
                elif kind=='unbound':session.agent._tr_recovery_route_path=lambda step:None
                elif kind=='legacy_bound':
                    class Legacy:
                        def recovery_path(self,step):return None
                    session.agent._tr_recovery_route_path=Legacy().recovery_path
                elif kind=='stale':nav.step=3
                elif kind=='position':nav.pos=np.array([np.nan,2.])
                elif kind=='rotation':nav.R=np.zeros((2,2))
                elif kind=='points':nav.points=np.array([[0.,0.],[0.,np.inf]])
                elif kind=='wrong_route':nav.points=np.array([[0.,0.],[0.,.5]])
                with patch.object(map_reference,'recover_terminal_reference',create=True) as recover:
                    with self.assertRaises((ValueError,RuntimeError)):
                        session._planning_reference(actor,{})
                recover.assert_not_called()

    def test_a_none_return_cannot_claim_exhaustion_for_a_current_nonterminal_bound_navigation(self):
        session,_,_,actor,_,_=self.terminal_joint_fixture()
        nav=session.agent._tr_recovery_route_path.__self__
        nav.observe(np.array([0.,.5]),np.eye(2),4)
        with patch.object(progressive_runtime,'extended_reference',return_value=None), \
             patch.object(map_reference,'recover_terminal_reference',create=True) as recover:
            with self.assertRaisesRegex(ValueError,'not exhausted'):
                session._planning_reference(actor,{})
        recover.assert_not_called()

    def test_road_tracking_padding_is_not_counted_twice(self):
        original=lambda:(2.,1.)
        manager=NS(_ego_extent=original,planner_dt=.2)
        used=[]
        def road(owner,*args):
            used.append(owner._ego_extent())
            return {'ok':True}
        candidate=NS(path=NS(points=np.zeros((3,2))),waypoints=np.zeros((10,2)),
                     execution_bounds=[np.zeros((10,2)),np.zeros((10,2))])
        with patch.object(progressive_runtime,'validate_junction_road',
                          side_effect=lambda owner,*args:road(owner)):
            road_certificate(manager,NS(validate_road=road),candidate,None,(2.2,1.2))
        self.assertIs(manager._ego_extent,original)
        self.assertTrue(all(np.allclose(extent,(2.2,1.15)) for extent in used))
        for angle in np.linspace(-np.pi,np.pi,101):
            cosine=abs(np.cos(angle))
            self.assertGreaterEqual(1.15*cosine+.05+1e-12,1.2*cosine)

    def road_session_fixture(self):
        manager,baseline=self.manager_and_candidate()
        candidate=self.alternative(manager,baseline)
        candidate.kinematic_proof=dict(ok=True,horizon_s=2.,horizon_steps=10)
        manager._progressive_road_reference=np.column_stack((np.zeros(10),np.linspace(.25,8.,10)))
        native_diagnostic=dict(ok=False,reason='unchanged_original_native_diagnostic',samples=3)
        native_road=Mock(return_value=native_diagnostic)
        session=RiskSession.__new__(RiskSession)
        session.manager=manager;session.module=NS(validate_road=native_road)
        session.agent=NS(step=4);session.frame=dict(roi_bounds=[[-100.,-100.],[100.,100.]])
        session._effective_extent=(2.5,1.05)
        session._brake_cache=dict(contact=dict(ok=False),driving_surface=dict(ok=False,
            reason='recorded_unsafe_backup_surface'),backup_advisory=True)
        session.braking_certificate=Mock(return_value=session._brake_cache)
        manager._evaluate_candidate=Mock(wraps=manager._evaluate_candidate)
        manager._candidate_cost=Mock(wraps=manager._candidate_cost)
        return session,candidate,native_diagnostic,native_road

    def test_native_false_is_separate_from_derived_pass_and_remote_failure_is_not_execution_veto(self):
        session,candidate,native_diagnostic,native_road=self.road_session_fixture()
        metrics=candidate.metrics
        derived=[dict(ok=True,reason='derived_execution_road') for _ in range(4)]
        derived.append(dict(ok=False,reason='unexecuted_remote_geometry_failure'))
        with patch.object(progressive_runtime,'validate_junction_road',side_effect=derived) as validator:
            proof,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
        self.assertEqual(gate,'accepted');self.assertIsNone(rejection)
        self.assertEqual(native_road.call_count,5);self.assertEqual(validator.call_count,5)
        self.assertFalse(proof['native_road']['ok'])
        self.assertFalse(proof['native_nominal_road']['ok'])
        self.assertTrue(all(not r['ok'] for r in proof['native_execution_bounds_road']))
        self.assertFalse(proof['native_full_geometry_road']['ok'])
        self.assertFalse(proof['full_geometry_road']['ok'])
        self.assertTrue(proof['road']['ok'] and proof['nominal_road']['ok'])
        self.assertTrue(all(r['ok'] for r in proof['execution_bounds_road']))
        self.assertEqual(native_diagnostic,dict(ok=False,reason='unchanged_original_native_diagnostic',samples=3))
        self.assertIs(candidate.metrics,metrics)
        self.assertFalse(candidate.metrics.admissible_safe)
        self.assertFalse(proof['native_admissible'])
        self.assertFalse(proof['brake']['contact']['ok'])
        self.assertFalse(proof['brake']['driving_surface']['ok'])
        self.assertTrue(proof['driving_surface']['ok'])
        self.assertTrue(proof['backup_advisory'])
        # The first derived call receives the whole spatial execution arc,
        # followed by the three clocked paths and the separate remote geometry.
        first=validator.call_args_list[0][0][1]
        self.assertEqual(proof['road_points'],first.tolist())
        self.assertLess(first[-1,1],candidate.path.points[-1,1])
        self.assertIs(validator.call_args_list[1][0][1],candidate.waypoints)
        self.assertIs(validator.call_args_list[2][0][1],candidate.execution_bounds[0])
        self.assertIs(validator.call_args_list[3][0][1],candidate.execution_bounds[1])

    def test_each_derived_execution_road_failure_remains_a_hard_rejection(self):
        for rejected_index,label in enumerate(('prefix','nominal','slow','fast')):
            with self.subTest(road_role=label):
                session,candidate,original,_=self.road_session_fixture()
                self.surface_mock.reset_mock()
                derived=[dict(ok=True,reason='derived_clear') for _ in range(5)]
                derived[rejected_index]=dict(ok=False,reason='actual_'+label+'_road_failure')
                with patch.object(progressive_runtime,'validate_junction_road',side_effect=derived):
                    proof,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
                self.assertIsNone(proof);self.assertEqual(gate,'road')
                selected=[rejection['road'],rejection['nominal_road']]+rejection['execution_bounds_road']
                self.assertFalse(selected[rejected_index]['ok'])
                self.assertIn('nominal_road',rejection)
                self.assertFalse(original['ok'])
                self.surface_mock.assert_not_called()
                self.assertEqual(rejection['driving_surface'],dict(
                    contract=progressive_runtime.DRIVING_SURFACE_CONTRACT,ok=False,
                    reason='not_executed_old_road_rejected',mode='rejected',
                    physical=None,tracking_effective=None))
                session.braking_certificate.assert_not_called()
                session.manager._evaluate_candidate.assert_not_called()
                session.manager._candidate_cost.assert_not_called()

    def test_execution_extent_is_restored_if_derived_road_validation_raises(self):
        session,candidate,original,_=self.road_session_fixture()
        physical=session.manager._ego_extent
        with patch.object(progressive_runtime,'validate_junction_road',side_effect=ValueError('invalid road model')):
            with self.assertRaisesRegex(ValueError,'invalid road model'):
                road_certificate(session.manager,session.module,candidate,NS(),session._effective_extent)
        self.assertEqual(session.manager._ego_extent,physical)
        self.assertEqual(session.manager._ego_extent(),physical())
        self.assertFalse(original['ok'])

    def test_full_surface_failure_rejects_even_when_every_native_and_derived_road_passes(self):
        session,candidate,_,_=self.road_session_fixture()
        failure=dict(contract='sampled_physical_body_with_initial_tracking_margin_recovery_v2',ok=False,
                     reason='rear_corner_outside_driving_surface',input_sha256=dict(geometry='recorded_geometry'))
        with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'driving_surface_certificate',return_value=failure) as surface:
            proof,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
        self.assertIsNone(proof);self.assertEqual(gate,'driving_surface')
        self.assertIs(rejection,failure)
        self.assertIs(surface.call_args[0][1],candidate)
        self.assertEqual(surface.call_args[0][3],session._effective_extent)
        self.assertEqual(surface.call_args[0][0]._ego_extent(),(2.45,1.0))
        session.braking_certificate.assert_not_called()
        session.manager._evaluate_candidate.assert_not_called()
        session.manager._candidate_cost.assert_not_called()

    def test_nominal_navigation_handoff_candidate_has_the_same_mandatory_surface_gate(self):
        session,candidate,_,_=self.road_session_fixture()
        candidate.path.name='nav_nominal_execution'
        candidate.nominal_execution_proof=dict(execution_source='NAV_PP_V1_held_nominal_steer_v1')
        with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'driving_surface_certificate',return_value=dict(ok=False,
                 reason='handoff_whole_body_not_driving')):
            proof,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
        self.assertIsNone(proof);self.assertEqual(gate,'driving_surface')
        self.assertFalse(rejection['ok']);session.braking_certificate.assert_not_called()

    def test_fixed_route_corridor_gates_moving_and_actual_nav_after_p20_gates(self):
        for kind in ('moving','handoff'):
            for rejected in ('physical','prefix'):
                with self.subTest(kind=kind,rejected=rejected):
                    session,candidate,_,_=self.road_session_fixture()
                    if kind=='handoff':
                        candidate.nominal_execution_proof=dict(execution_source='NAV_PP_V1_held_nominal_steer_v1')
                    actor=NS()
                    fixed=dict(ok=False,physical=dict(ok=rejected!='physical'),prefix=dict(ok=rejected!='prefix'))
                    self.fixed_corridor.certify.return_value=fixed
                    with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)):
                        result,gate,record=session.certify(OccupancyField([],.2),candidate,actor)
                    self.assertIsNone(result);self.assertEqual(gate,'route_corridor')
                    self.assertIs(record['route_corridor'],fixed)
                    self.assertEqual(record['geometry'],candidate.path.points.tolist())
                    self.fixed_corridor.certify.assert_called_with(session.manager,actor,
                        record['driving_surface'],record['execution_prefix'])
                    self.assertEqual(record['execution_prefix']['control']['kind'],
                        'NAV_longitudinal_domain' if kind=='handoff' else 'prepared_L2_GEOMETRIC_ACCEL_V2')
                    session.manager._candidate_cost.assert_not_called()

    def test_route_corridor_rejection_keeps_evidence_and_scans_next_control(self):
        session,rows,ranked,data=self.selection_fixture(2)
        original=session.certify.side_effect
        failed=dict(route_corridor=dict(ok=False),geometry=[[0.,1.]],driving_surface=dict(ok=True),
                    execution_prefix=dict(ok=True))
        session.certify.side_effect=lambda field,candidate,actor: (
            (None,'route_corridor',failed) if candidate.index==0 else original(field,candidate,actor))
        with patch.object(progressive_runtime,'control_preview_certificate',return_value=self.preview_result(ok=True)):
            chosen=session.select_moving(None,NS(),ranked,rows,data)
        self.assertEqual(chosen[0],1)
        self.assertEqual(rows[0]['gate'],'route_corridor')
        self.assertTrue(all(rows[0][k] is v for k,v in failed.items()))
        self.assertEqual(data['control_preview_selection']['attempted_indices'],[1])

    def test_false_brake_corridor_remains_diagnostic(self):
        session,_,brake,actor,_,_=self.terminal_joint_fixture()
        session._brake_cache=None;session.manager._progressive_emergency_candidate=brake
        fixed=dict(ok=False,physical=dict(ok=False),prefix=dict(ok=True))
        self.fixed_corridor.certify.return_value=fixed
        with patch.object(fixtures.native,'validate_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)):
            record=session.braking_certificate(OccupancyField([],.2),actor)
        self.assertIs(record['route_corridor'],fixed)
        self.assertEqual(record['execution_prefix']['control']['kind'],'exact_brake')
        self.assertTrue(record['contact']['ok'])

    def test_missing_corridor_input_preserves_executed_steer_emergency(self):
        session,baseline,brake,actor,_,_=self.terminal_joint_fixture()
        with patch.object(RiskSession,'fixed_route_corridor',side_effect=OSError('missing map')), \
             patch.object(progressive_runtime,'executed_braking_rollout',return_value=brake):
            proposal=session.joint_plan(2,'REPLAN','recommended_trajectory','first_l2',baseline,baseline)
        self.assertIsNone(proposal)
        self.assertTrue(session.manager._progressive_must_stop)
        self.assertIs(session.manager._progressive_emergency_candidate,brake)
        self.assertEqual(session.manager._progressive_brake_steer,actor.get_control().steer)
        self.assertEqual(session.frame['error'],'missing map')

    def test_joint_handoff_records_true_surface_or_keeps_field_emergency_when_false(self):
        for allowed in (False,True):
            with self.subTest(surface_allowed=allowed):
                session,baseline,brake,actor,recovered,provenance=self.terminal_joint_fixture()
                baseline.kinematic_proof=dict(ok=True,horizon_s=2.,horizon_steps=10)
                baseline.nominal_execution_proof=dict(execution_source='NAV_PP_V1_held_nominal_steer_v1')
                failure=dict(contract='sampled_physical_body_with_initial_tracking_margin_recovery_v2',ok=False,
                             reason='nominal_complete_body_surface_failed')
                def surface(manager,candidate,owner,extent):
                    return (dict(contract='sampled_physical_body_with_initial_tracking_margin_recovery_v2',ok=True)
                            if candidate is brake or allowed else failure)
                with patch.object(map_reference,'recover_terminal_reference',return_value=(recovered,provenance)), \
                     patch.object(progressive_runtime,'executed_braking_rollout',return_value=brake), \
                     patch.object(progressive_runtime,'generate',return_value=[]), \
                     patch.object(progressive_runtime,'assemble',return_value=OccupancyField([],.2)), \
                     patch.object(progressive_runtime,'route_alignment',return_value=dict(ok=True)), \
                     patch.object(progressive_runtime,'nominal_execution_candidate',return_value=baseline), \
                     patch.object(fixtures.native,'validate_road',return_value=dict(ok=True)), \
                     patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
                     patch.object(progressive_runtime,'driving_surface_certificate',side_effect=surface):
                    self.assertIsNone(session.joint_plan(0,'NORMAL','planner','nominal_ready',baseline,baseline))
                self.assertEqual(session.frame['nominal_execution_gate'],
                                 'accepted' if allowed else 'driving_surface')
                self.assertTrue(session.frame['physical_body_driving_surface_required'])
                self.assertEqual(session.frame['driving_surface_contract'],
                                 progressive_runtime.DRIVING_SURFACE_CONTRACT)
                self.assertNotIn('full_body_driving_surface_required',session.frame)
                self.assertTrue(session.frame['actual_command_prefix_required'])
                self.assertEqual(session.frame['execution_prefix_contract'],
                                 progressive_runtime.EXECUTION_PREFIX_CONTRACT)
                self.assertTrue(session.frame['control_preview_ranking_required'])
                self.assertEqual(session.frame['control_preview_contract'],
                                 progressive_runtime.CONTROL_PREVIEW_CONTRACT)
                if allowed:
                    self.assertEqual(session.frame['gate'],'handoff')
                    self.assertTrue(session.frame['handoff']['candidate']['driving_surface']['ok'])
                    self.assertFalse(session.active)
                    self.assertFalse(session.manager._progressive_must_stop)
                else:
                    self.assertEqual(session.frame['gate'],'field_emergency')
                    self.assertIs(session.frame['nominal_execution_rejection'],failure)
                    self.assertTrue(session.frame['emergency_candidate']['driving_surface']['ok'])
                    self.assertTrue(session.active)
                    self.assertTrue(session.manager._progressive_must_stop)

    def test_braking_surface_failure_is_recorded_in_complete_emergency_certificate(self):
        session,_,brake,actor,_,_=self.terminal_joint_fixture()
        session._brake_cache=None
        session.manager._progressive_emergency_candidate=brake
        failure=dict(contract='sampled_physical_body_with_initial_tracking_margin_recovery_v2',ok=False,
                     reason='held_brake_body_outside_driving_surface')
        with patch.object(fixtures.native,'validate_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'driving_surface_certificate',return_value=failure) as surface:
            result=session.braking_certificate(OccupancyField([],.2),actor)
        self.assertIs(result['driving_surface'],failure)
        self.assertTrue(result['contact']['ok'])
        self.assertEqual(result['backup_control'],dict(steer=0.,throttle=0.,brake=1.))
        self.assertEqual(result['speed'],0.)
        self.assertEqual(surface.call_args[0][3],session._effective_extent)

    def test_surface_is_called_with_full_extent_after_native_width_adjustment_is_restored(self):
        session,candidate,_,_=self.road_session_fixture()
        physical=session.manager._ego_extent
        calls=[]
        def surface(manager,shape,actor,extent):
            calls.append((manager._ego_extent==physical,manager._ego_extent(),extent,shape))
            return dict(ok=True,reason='explicit_full_tracking_extent')
        with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'driving_surface_certificate',side_effect=surface):
            result,gate,_=session.certify(OccupancyField([],.2),candidate,NS())
        self.assertEqual(gate,'accepted')
        self.assertEqual(calls,[(True,physical(),session._effective_extent,candidate)])
        self.assertTrue(result['driving_surface']['ok'])

    def test_initial_tracking_margin_recovery_keeps_full_contact_extent_and_nested_proof(self):
        session,candidate,_,_=self.road_session_fixture()
        recovery=dict(contract=progressive_runtime.DRIVING_SURFACE_CONTRACT,ok=True,
            reason='physical_complete_initial_tracking_margin_recovery',
            mode='initial_tracking_margin_recovery',physical=dict(ok=True),
            tracking_effective=dict(ok=False,reason='outside_driving_surface',
                failure=dict(pose_index=0)),recovery=dict(point_in_tracking_ring=True))
        with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'driving_surface_certificate',return_value=recovery), \
             patch.object(progressive_runtime,'continuous_contact',wraps=progressive_runtime.continuous_contact) as contact:
            result,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
        self.assertEqual(gate,'accepted');self.assertIsNone(rejection)
        self.assertIs(result['driving_surface'],recovery)
        self.assertEqual(contact.call_args[0][3],session._effective_extent)
        self.assertFalse(result['driving_surface']['tracking_effective']['ok'])
        self.assertTrue(result['driving_surface']['physical']['ok'])

    def test_physical_or_future_effective_surface_failure_still_rejects(self):
        for mode,physical_ok,pose_index in [('physical_failure',False,0),('future_margin_failure',True,3)]:
            with self.subTest(mode=mode):
                session,candidate,_,_=self.road_session_fixture()
                failure=dict(contract=progressive_runtime.DRIVING_SURFACE_CONTRACT,ok=False,
                    reason=mode,mode='rejected',physical=dict(ok=physical_ok),
                    tracking_effective=dict(ok=False,reason='outside_driving_surface',
                        failure=dict(pose_index=pose_index)))
                with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)), \
                     patch.object(progressive_runtime,'driving_surface_certificate',return_value=failure):
                    result,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
                self.assertIsNone(result);self.assertEqual(gate,'driving_surface')
                self.assertIs(rejection,failure)
                session.braking_certificate.assert_not_called()

    def test_braking_surface_is_not_skipped_when_existing_road_is_false(self):
        session,_,brake,actor,_,_=self.terminal_joint_fixture()
        session._brake_cache=None;session.manager._progressive_emergency_candidate=brake
        failure=dict(contract=progressive_runtime.DRIVING_SURFACE_CONTRACT,ok=False,
            mode='rejected',physical=dict(ok=False),tracking_effective=dict(ok=False),
            reason='physical_body_not_driving')
        with patch.object(fixtures.native,'validate_road',return_value=dict(ok=False)), \
             patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=False)), \
             patch.object(progressive_runtime,'driving_surface_certificate',return_value=failure) as surface:
            result=session.braking_certificate(OccupancyField([],.2),actor)
        surface.assert_called_once_with(session.manager,brake,actor,session._effective_extent)
        self.assertIs(result['driving_surface'],failure)
        self.assertFalse(result['road']['ok'])
        self.assertFalse(result['driving_surface']['physical']['ok'])

    def test_actual_command_prefix_road_contact_and_roi_are_mandatory_after_old_gates_pass(self):
        original=self.prefix_mock.side_effect
        for failed in ('road','contact','roi'):
            with self.subTest(failed=failed):
                session,candidate,_,_=self.road_session_fixture()
                if failed=='roi':session.frame['roi_bounds']=[[-1.,-1.],[1.,1.]]
                def prefix(*args):
                    proof=original(*args)
                    if failed!='roi':proof[failed]['ok']=False
                    return proof
                self.prefix_mock.side_effect=prefix
                with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)):
                    proof,gate,rejection=session.certify(OccupancyField([],.2),candidate,NS())
                self.assertIsNone(proof);self.assertEqual(gate,'execution_prefix')
                self.assertFalse(rejection['ok'])
                key='roi_support' if failed=='roi' else failed
                self.assertFalse(rejection[key]['ok'])
                control=rejection['control']
                self.assertEqual(control['kind'],'prepared_L2_GEOMETRIC_ACCEL_V2')
                self.assertEqual(control['request']['geometry'],candidate.path.points.tolist())
                self.assertEqual(control['request']['ego_speed_mps'],session.manager._current_ego_speed)
                self.assertEqual(control['result'],progressive_runtime.compute_control(control['request']))
                session.braking_certificate.assert_not_called()
        self.prefix_mock.side_effect=original

    def test_certified_moving_prefix_retains_same_frame_control_and_full_tracking_roi(self):
        session,candidate,_,_=self.road_session_fixture()
        field=OccupancyField([],.2)
        with patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)):
            proof,gate,_=session.certify(field,candidate,NS())
        self.assertEqual(gate,'accepted')
        prefix=proof['execution_prefix'];self.assertTrue(prefix['ok'])
        self.assertEqual(prefix['control']['request']['step'],session.agent.step)
        self.assertEqual(prefix['roi_support']['full_tracking_extent'],list(session._effective_extent))
        self.assertEqual(self.prefix_mock.call_args[0][3],session._effective_extent)
        self.assertIs(self.prefix_mock.call_args[0][-1],field)

    def test_false_actual_braking_prefix_is_preserved_as_advisory_without_claiming_safety(self):
        session,_,brake,actor,_,_=self.terminal_joint_fixture()
        session._brake_cache=None;session.manager._progressive_emergency_candidate=brake
        original=self.prefix_mock.side_effect
        def prefix(*args):
            proof=original(*args);proof['road']['ok']=False;return proof
        self.prefix_mock.side_effect=prefix
        with patch.object(fixtures.native,'validate_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)):
            proof=session.braking_certificate(OccupancyField([],.2),actor)
        self.assertFalse(proof['execution_prefix']['ok'])
        self.assertFalse(proof['execution_prefix']['road']['ok'])
        self.assertEqual(proof['execution_prefix']['control'],dict(kind='exact_brake',
            command=dict(steer=0.,throttle=0.,brake=1.)))

    def test_unavailable_braking_prefix_model_remains_a_complete_false_diagnostic(self):
        session,_,brake,actor,_,_=self.terminal_joint_fixture()
        session._brake_cache=None;session.manager._progressive_emergency_candidate=brake
        original=self.prefix_mock.side_effect
        def prefix(*args):
            proof=original(*args);proof['model']=None
            proof['road']=dict(ok=False,reason='execution_prefix_unavailable')
            proof['contact']=dict(ok=False,reason='invalid_prefix_model')
            return proof
        self.prefix_mock.side_effect=prefix
        with patch.object(fixtures.native,'validate_road',return_value=dict(ok=True)), \
             patch.object(progressive_runtime,'validate_junction_road',return_value=dict(ok=True)):
            proof=session.braking_certificate(OccupancyField([],.2),actor)
        self.assertIsNone(proof['execution_prefix']['model'])
        self.assertFalse(proof['execution_prefix']['ok'])
        self.assertEqual(proof['execution_prefix']['roi_support']['reason'],'execution_prefix_model_unavailable')
        self.assertEqual(proof['backup_control'],dict(steer=0.,throttle=0.,brake=1.))

    def selection_fixture(self,count,unsafe=()):
        session=RiskSession.__new__(RiskSession);session.manager=NS()
        candidates=[NS(index=i,name='candidate_'+str(i))for i in range(count)]
        rows=[dict(path=c.name,gate='ranked',cost=float(c.index))for c in candidates]
        ranked=[(float(c.index),c.index,c,float(c.index)/10.)for c in reversed(candidates)]
        def certify(field,candidate,actor):
            if candidate.index in unsafe:return None,'contact',dict(ok=False)
            return dict(execution_prefix=dict(index=candidate.index,
                control=dict(candidate=candidate.index)),full_geometry_road=dict(ok=True)),'accepted',None
        session.certify=Mock(side_effect=certify)
        return session,rows,ranked,{}

    def preview_result(self,ok=False,available=True):
        return dict(contract=progressive_runtime.CONTROL_PREVIEW_CONTRACT,
                    available=available,ok=ok,reason='explicit_test_road_preview')

    def test_preview_prefers_later_core_safe_candidate_without_shadowing_prepared_control(self):
        session,rows,ranked,data=self.selection_fixture(3)
        with patch.object(progressive_runtime,'control_preview_certificate',side_effect=[
                self.preview_result(),self.preview_result(ok=True)]) as preview:
            chosen=session.select_moving(None,NS(),ranked,rows,data)
        self.assertEqual(chosen[0],1)
        self.assertEqual(session.certify.call_count,2);self.assertEqual(preview.call_count,2)
        self.assertEqual(rows[0]['execution_prefix']['control'],dict(candidate=0))
        self.assertEqual(rows[1]['execution_prefix']['control'],dict(candidate=1))
        self.assertEqual(data['control_preview_selection'],dict(
            contract=progressive_runtime.CONTROL_PREVIEW_CONTRACT,maximum_attempts=19,
            attempted_indices=[0,1],first_core_safe_index=0,selected_index=1,reason='first_preview_pass',
            selected_preview_ok=True,core_evaluated_count=2,core_safe_count=2,preview_attempts=2))
        self.assertEqual(rows[2]['gate'],'ranked')

    def test_preview_budget_counts_core_safe_candidates_and_falls_back_without_stopping(self):
        session,rows,ranked,data=self.selection_fixture(55,unsafe=range(30))
        with patch.object(progressive_runtime,'control_preview_certificate',return_value=self.preview_result()) as preview:
            chosen=session.select_moving(None,NS(),ranked,rows,data)
        self.assertEqual(chosen[0],30);self.assertEqual(preview.call_count,19)
        self.assertEqual(session.certify.call_count,49)
        selection=data['control_preview_selection']
        self.assertEqual(selection['attempted_indices'],list(range(30,49)))
        self.assertEqual(selection['reason'],'budget_exhausted_first_core_fallback')
        self.assertEqual(selection['core_safe_count'],19)
        self.assertFalse(selection['selected_preview_ok'])
        self.assertEqual(rows[49]['gate'],'ranked')

    def test_preview_pool_exhaustion_returns_first_core_and_no_core_scans_the_entire_pool(self):
        session,rows,ranked,data=self.selection_fixture(3)
        with patch.object(progressive_runtime,'control_preview_certificate',return_value=self.preview_result()):
            chosen=session.select_moving(None,NS(),ranked,rows,data)
        self.assertEqual(chosen[0],0)
        self.assertEqual(data['control_preview_selection']['reason'],'pool_exhausted_first_core_fallback')
        session,rows,ranked,data=self.selection_fixture(25,unsafe=range(25))
        with patch.object(progressive_runtime,'control_preview_certificate') as preview:
            chosen=session.select_moving(None,NS(),ranked,rows,data)
        self.assertIsNone(chosen);self.assertEqual(session.certify.call_count,25);preview.assert_not_called()
        self.assertEqual(data['control_preview_selection']['reason'],'no_core_safe_candidate')

    def test_preview_unavailable_or_malformed_falls_back_to_first_core_proof(self):
        for second in (self.preview_result(available=False),None,ValueError('preview unavailable')):
            with self.subTest(second=second):
                session,rows,ranked,data=self.selection_fixture(4)
                with patch.object(progressive_runtime,'control_preview_certificate',side_effect=[self.preview_result(),second]):
                    chosen=session.select_moving(None,NS(),ranked,rows,data)
                self.assertEqual(chosen[0],0)
                self.assertEqual(rows[0]['execution_prefix']['control'],dict(candidate=0))
                self.assertFalse(rows[1]['control_preview']['available'])
                self.assertEqual(data['control_preview_selection']['reason'],'unavailable_first_core_fallback')
                self.assertEqual(session.certify.call_count,2)

    def test_preview_never_bypasses_a_failed_core_gate(self):
        session,rows,ranked,data=self.selection_fixture(2,unsafe=[0])
        with patch.object(progressive_runtime,'control_preview_certificate',return_value=self.preview_result(ok=True)) as preview:
            chosen=session.select_moving(None,NS(),ranked,rows,data)
        self.assertEqual(chosen[0],1);preview.assert_called_once()
        self.assertEqual(rows[0]['gate'],'contact')
        self.assertNotIn('control_preview',rows[0])
        self.assertEqual(data['control_preview_selection']['attempted_indices'],[1])

    def duplicate_fallback_finish_fixture(self):
        manager,_=self.manager_and_candidate()
        manager._current_ego_speed=2.+1e-8
        reference=np.column_stack((np.zeros(120),np.linspace(.25,28.,120)))
        pool=list(generate(manager,fixtures.native,reference,[0.],8.,transitions=(12.,)))
        near=sorted([c for _,c in pool if abs(c.command_speed-2.)<1e-6],key=lambda c:c.command_speed)
        self.assertEqual(len(near),2)
        self.assertNotEqual(near[0].command_speed,near[1].command_speed)
        self.assertEqual(near[0].name,near[1].name)
        np.testing.assert_array_equal(near[0].waypoints,near[1].waypoints)
        session=RiskSession.__new__(RiskSession)
        session.manager=manager;session.agent=NS(step=4);session.batch=(4,2)
        session.streams=NS(stamps=dict(ego=1.,rsu=1.),sensor_ms=0.)
        session.active=True;session.was_active=False;session.original_level=2
        session._effective_extent=(2.5,1.05);session._tracking_certificate=None
        session.frame=dict(gate='selected',tracks=[],selected_candidate_index=0,
            candidates=[dict(path=c.name,xy=c.waypoints.tolist(),geometry=c.path.points.tolist(),
                speed=c.command_speed,gate='accepted' if i==0 else 'certified',
                native_admissible=False) for i,c in enumerate(near)])
        result=NS(selected=near[0],level=2,reason='two_pass_remote_fallback',command_speed=near[0].command_speed)
        return session,result

    def test_two_pass_finish_keeps_only_exact_chosen_near_duplicate_fallback_accepted(self):
        session,result=self.duplicate_fallback_finish_fixture()
        session.finish(result)
        rows=session.pending['candidates']
        self.assertEqual([r['gate'] for r in rows],['accepted','certified'])
        self.assertEqual(sum(r['gate']=='accepted' for r in rows),1)
        self.assertEqual(rows[0]['speed'],result.command_speed)
        self.assertTrue(all(r['native_admissible'] is False for r in rows))

    def test_missing_or_invalid_exact_chosen_index_cannot_rely_on_name_allclose(self):
        for index in (None,-1,2,True):
            with self.subTest(index=index):
                session,result=self.duplicate_fallback_finish_fixture()
                session.frame['selected_candidate_index']=index
                with self.assertRaisesRegex(RuntimeError,'Missing exact progressive selected candidate identity'):
                    session.finish(result)

    def test_new_joint_owner_releases_only_native_path_lock(self):
        manager,_=self.manager_and_candidate()
        manager.lane_change_lock_remaining=1
        manager.lane_change_target_lane_id=-2
        manager._post_bypass_active=True
        manager.release_frames=2
        ref=RiskSession.__new__(RiskSession);ref.manager=manager;ref.active=False
        self.assertTrue(ref.take_ownership())
        self.assertTrue(ref.active)
        self.assertFalse(manager._lane_change_execution_active())
        self.assertFalse(manager._post_bypass_active)
        self.assertEqual(manager.release_frames,2)
        self.assertEqual(manager._progressive_path_owner,'continuous_contact_joint_planner')

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        destination = Path(self.directory.name)
        progressive_staging.stage(ROOT, destination)
        namespace = {}
        source = (destination/'native_result.py').read_text()
        exec(compile(source, '<tested_progressive_native_result>', 'exec'), namespace)
        self.make_result = namespace['_make_result']
        # These tests exercise the real arbitration/packing chain. Public map
        # sampling has its own independent geometry tests; fake actors here
        # supply no map, so stub only that new external certificate boundary.
        self.surface_patch=patch.object(progressive_runtime,'driving_surface_certificate',
            return_value=dict(contract='sampled_physical_body_with_initial_tracking_margin_recovery_v2',ok=True,
                              reason='explicit_test_surface_certificate'))
        self.surface_mock=self.surface_patch.start()
        self.addCleanup(self.surface_patch.stop)
        self.fixed_corridor=Mock(context=dict(contract=progressive_runtime.ROUTE_CORRIDOR_CONTRACT))
        self.fixed_corridor.certify.return_value=dict(contract=progressive_runtime.ROUTE_CORRIDOR_CONTRACT,ok=True)
        fixed_patch=patch.object(RiskSession,'fixed_route_corridor',return_value=self.fixed_corridor)
        fixed_patch.start();self.addCleanup(fixed_patch.stop)
        self.roi_patch=patch.object(progressive_runtime,'execution_prefix_roi',return_value=dict(
            points=[[-10.,-10.],[-10.,10.],[10.,-10.],[10.,10.]],bounds=[[-10.,-10.],[10.,10.]],
            method='explicit_test_prefix_ROI'))
        self.roi_patch.start();self.addCleanup(self.roi_patch.stop)
        def prefix(manager,candidate,actor,extent,control,step,field):
            return dict(contract=progressive_runtime.EXECUTION_PREFIX_CONTRACT,control=control,
                model=dict(input_sha256='test_model_hash',residual_envelope=dict(maximum_offset_m=.04,
                    growth='linear_from_zero_over_hold',hold_s=.2,axes='actor_origin_local_right_forward'),
                    branches=[dict(times_s=(np.arange(41)*.005).tolist(),
                        local_poses=np.column_stack((np.zeros(41),np.arange(41)*.005,np.zeros(41))).tolist()) for _ in range(30)]),
                road=dict(ok=True),contact=dict(ok=True))
        self.prefix_patch=patch.object(progressive_runtime,'execution_prefix_certificate',side_effect=prefix)
        self.prefix_mock=self.prefix_patch.start();self.addCleanup(self.prefix_patch.stop)

    def manager_and_candidate(self):
        native = fixtures.native
        manager = native.MultiLevelDecisionManager({'mode':'perception','max_speed':8.,
            'debug_auto_dump':0,'debug_log_dir':self.directory.name})
        manager._current_timestamp = 1.
        manager._current_ego_speed = .7
        manager._current_ego_actor = None
        manager._physical_predictions = []
        manager._nominal_curvature = 0.
        manager._nominal_steer = 0.
        manager._progressive_execution_physics=(2.8711286,np.radians(70.),
            [(0.,1.),(20.,.9),(60.,.8),(120.,.7)])
        route = np.column_stack((np.zeros(10), np.linspace(.8,8.,10)))
        path = native.PathCandidate('keep', route)
        path.nominal_speed = 1.2
        candidate = manager._combine_path_profile(path, native.MotionProfile('cruise','cruise',1.))
        manager._evaluate_candidate(candidate, [])
        manager._candidate_cost(candidate)
        manager._make_result = MethodType(self.make_result, manager)
        return manager, candidate

    def invoke(self, manager, baseline):
        return manager._make_result(2, 'REPLAN', 'recommended_trajectory', 'native_margin_only',
            baseline, baseline, [baseline], [baseline], None, manager._current_ego_speed)

    def alternative(self, manager, baseline):
        native = fixtures.native
        path = native.PathCandidate('field_progressive_test', baseline.path.points.copy())
        path.nominal_speed = 1.2
        alternative = manager._combine_path_profile(path, native.MotionProfile('cruise','cruise',1.))
        # This represents a native clearance-margin rejection, rather than
        # contact. The progressive hook must not rewrite these observations.
        alternative.metrics = native.TrajectoryMetrics(collision_free=True,
            admissible_safe=False, preferred_safe=False, min_clearance=.25)
        original_evaluate = manager._evaluate_candidate
        def evaluate(candidate, *args, **kwargs):
            return candidate if candidate is alternative else original_evaluate(candidate, *args, **kwargs)
        manager._evaluate_candidate = evaluate
        return alternative

    def test_first_l2_missing_actor_or_current_inputs_requires_stop(self):
        for actor, fresh, batch in ((None,True,(4,2)), (NS(),False,(4,2)), (NS(),True,(3,2))):
            with self.subTest(actor_missing=actor is None,fresh=fresh,batch=batch):
                manager, baseline = self.manager_and_candidate()
                manager._current_ego_actor = actor
                session = RiskSession.__new__(RiskSession)
                session.manager = manager
                session.agent = NS(step=4)
                session.active = False
                session.streams = NS(dual_fresh=fresh)
                session.batch = batch
                proposal = session.joint_plan(2,'REPLAN','recommended_trajectory',
                    'first_l2',baseline,baseline)
                self.assertIsNone(proposal)
                self.assertTrue(manager._progressive_must_stop)
                self.assertEqual(session.frame['gate'],'field_emergency')
                self.assertFalse(session.frame['active_owned'])
                self.assertEqual(session.frame['original_level'],2)

    def test_inactive_normal_decision_does_not_claim_progressive_stop_authority(self):
        manager, baseline = self.manager_and_candidate()
        session = RiskSession.__new__(RiskSession)
        session.manager = manager
        session.active = False
        self.assertIsNone(session.joint_plan(0,'NORMAL','planner','normal',baseline,baseline))
        self.assertFalse(manager._progressive_must_stop)

    def test_current_contact_contract_executes_without_rewriting_native_margin_metrics(self):
        manager, baseline = self.manager_and_candidate()
        alternative = self.alternative(manager,baseline)
        observations = alternative.metrics
        alternative._progressive_certificate = dict(ok=True,contract=CONTRACT,timestamp=1.)
        manager.progressive_field_plan = lambda *args:(alternative,'recommended_trajectory','current_proof')
        result = self.invoke(manager,baseline)
        self.assertEqual(result.level,2)
        self.assertEqual(result.control_mode,'recommended_trajectory')
        self.assertIs(result.selected,alternative)
        self.assertIs(alternative.metrics,observations)
        self.assertTrue(result.selected_metrics.collision_free)
        self.assertFalse(result.selected_metrics.admissible_safe)
        self.assertFalse(result.selected_metrics.preferred_safe)
        self.assertEqual(result.selected_metrics.min_clearance,.25)

    def test_missing_stale_and_wrong_contract_certificates_cannot_gain_authority(self):
        certificates=(None,dict(ok=True,contract=CONTRACT,timestamp=.8),
            dict(ok=True,contract='other_contract',timestamp=1.),
            dict(ok=False,contract=CONTRACT,timestamp=1.))
        for certificate in certificates:
            with self.subTest(certificate=certificate):
                manager,baseline=self.manager_and_candidate()
                alternative=self.alternative(manager,baseline)
                if certificate is not None:
                    alternative._progressive_certificate=certificate
                manager.progressive_field_plan=lambda *args:(alternative,'recommended_trajectory','invalid_proof')
                with self.assertRaisesRegex(RuntimeError,'Invalid current progressive contact authority'):
                    self.invoke(manager,baseline)
                self.assertIsNone(getattr(manager,'_last_result',None))
                self.assertFalse(alternative.metrics.admissible_safe)

    def test_no_certified_proposal_returns_native_l3_and_actual_full_brake_override(self):
        manager,baseline=self.manager_and_candidate()
        manager._progressive_must_stop=True
        manager.progressive_field_plan=lambda *args:None
        result=self.invoke(manager,baseline)
        self.assertEqual(result.level,3)
        self.assertEqual(result.state,'TAKEOVER')
        self.assertEqual(result.control_mode,'emergency_brake')
        self.assertEqual(result.command_speed,0.)
        self.assertEqual(result.selected.profile.kind,'stop')
        # Run the real dependency-heavy agent's small longitudinal override
        # AST without importing its models, sensors, or CARLA client.
        source=ROOT/'simulation/leaderboard/team_code/pnp_infer_action_e2e.py'
        tree=ast.parse(source.read_text())
        overrides=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.If):
                attributes={item.attr for item in ast.walk(node.test) if isinstance(item,ast.Attribute)}
                strings={item.s for item in ast.walk(node.test) if isinstance(item,ast.Str)}
                if {'control_mode','motionnet_passthrough'}<=attributes and {'emergency_brake','hold'}<=strings:
                    overrides.append(node)
        self.assertEqual(len(overrides),1)
        program=ast.parse('pass')
        program.body=overrides
        scope=dict(decision=result,june_bridge=NS(motionnet_passthrough=False),throttle=.75,brake=.02)
        exec(compile(ast.fix_missing_locations(program),'<native_full_brake_override>','exec'),scope)
        self.assertEqual(scope['throttle'],0.)
        self.assertEqual(scope['brake'],1.)


if __name__=='__main__':
    unittest.main()
