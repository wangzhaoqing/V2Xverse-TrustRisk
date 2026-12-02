"""Optional road preview never changes the actual held-command certificate."""
import copy
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np

import test_progressive_execution_prefix as fixtures
from variants.progressive_l2.l2_field import control_preview as preview
from variants.progressive_l2.l2_field import execution_prefix as actual
from variants.progressive_l2.l2_field.field import OccupancyField
from variants.progressive_l2.l2_field.prefix_contact import certify_prefix_contact


class PreviewTests(unittest.TestCase):
    def fixture(self):
        manager,actor,candidate,control,road,snapshot,physical=fixtures.PrefixTests().fixture()
        base=actual.certify_execution_prefix(manager,candidate,actor,(.48,.28),control,4)
        base['contact']=certify_prefix_contact(OccupancyField([],.2),base['model'],(.48,.28))
        base['roi_support']=dict(ok=True)
        base['ok']=base['road']['ok'] and base['contact']['ok']
        return manager,actor,candidate,control,road,base

    def test_first_fortyone_all_branch_values_metadata_and_request_are_immutable(self):
        _,_,_,_,_,base=self.fixture();before=copy.deepcopy(base)
        model=preview.extend_actual_command_prefix(base['model'])
        self.assertEqual(base,before)
        self.assertEqual(model['request'],base['model']['request'])
        self.assertEqual(model['request']['hold_s'],.2)
        self.assertEqual(len(model['branches']),30)
        self.assertEqual(model['source_first_41_branches_sha256'],model['extended_first_41_branches_sha256'])
        for original,extended in zip(base['model']['branches'],model['branches']):
            self.assertEqual(preview._truncate_branch(extended),original)
            self.assertEqual(len(extended['local_poses']),81)
            self.assertEqual(len(extended['rear_local_poses']),81)
            self.assertEqual(extended['times_s'][-1],.4)
        self.assertEqual(model['source_actual_model_sha256'],actual.json_sha256(base['model']))

    def test_continued_coast_matches_rigid_rear_circle_without_resampling_first_hold(self):
        request=fixtures.PrefixTests.request();base=actual.generate_prefixes(request)
        model=preview.extend_actual_command_prefix(base)
        branch=next(b for b in model['branches'] if b['profile']=='command8_nominal' and b['transition_s']==0. and b['residual_mode']=='held')
        k=.05;s=.8;theta=k*s
        expected=[(1-math.cos(theta))/k+1.4*math.sin(theta),math.sin(theta)/k+1.4*(math.cos(theta)-1),theta]
        np.testing.assert_allclose(branch['local_poses'][-1],expected,atol=4e-8,rtol=0.)

    def test_preview_preserves_carryover_first_hold_and_all_branches(self):
        request=fixtures.PrefixTests.request()
        request['prior_applied_throttle']=.75
        base=actual.generate_prefixes(request)
        result=preview.extend_actual_command_prefix(base)
        self.assertEqual(actual.expected_branch_count(result),40)
        self.assertEqual([preview._truncate_branch(branch) for branch in result['branches']],base['branches'])
        _,hulls,_,_=actual.bank_body_hulls(result,(.4,.2),expected_nodes=81)
        self.assertEqual(len(hulls),81)

    def test_residual_decay_and_curvature_delay_keep_original_point_two_clock(self):
        request=fixtures.PrefixTests.request();request.update(initial_actor_right_mps=.3,initial_yaw_rate_rad_s=0.)
        request['command']=dict(steer=0.,throttle=0.,brake=0.)
        model=preview.extend_actual_command_prefix(actual.generate_prefixes(request))
        held=next(b for b in model['branches'] if b['profile']=='command8_nominal' and b['transition_s']==.2 and b['residual_mode']=='held')
        decayed=next(b for b in model['branches'] if b['profile']=='command8_nominal' and b['transition_s']==.2 and b['residual_mode']=='linear_decay')
        self.assertAlmostEqual(held['local_poses'][-1][0],.12)
        self.assertAlmostEqual(decayed['local_poses'][-1][0],.03)
        self.assertTrue(all(v[1]==0. for v in decayed['rear_body_velocity_mps'][41:]))
        self.assertEqual(model['residual_decay_clock_s'],.2)

    def test_future_error_square_preserves_first_hold_and_reaches_eight_centimetres(self):
        _,_,_,_,_,base=self.fixture();model=preview.extend_actual_command_prefix(base['model'])
        times,hulls,corners,_=actual.bank_body_hulls(model,(.4,.2),expected_nodes=81)
        original=actual.bank_body_hulls(base['model'],(.4,.2))[1]
        for first,extended in zip(original,hulls[:41]):np.testing.assert_array_equal(first,extended)
        np.testing.assert_allclose(hulls[-1].min(axis=0),corners[-1].min(axis=0)-.08,atol=1e-15)
        np.testing.assert_allclose(hulls[-1].max(axis=0),corners[-1].max(axis=0)+.08,atol=1e-15)
        self.assertEqual(model['residual_envelope'],preview.PREVIEW_ENVELOPE)

    def test_public_road_record_is_bound_to_full_actual_source_and_available(self):
        m,a,c,control,road,base=self.fixture();context=m._road_validation_context;before=copy.deepcopy(base)
        proof=preview.certify_control_preview(m,a,base)
        self.assertTrue(proof['available']);self.assertTrue(proof['ok'],proof)
        self.assertEqual(proof['source']['base_prefix_sha256'],actual.json_sha256(base))
        self.assertEqual(proof['source']['base_control_sha256'],actual.json_sha256(base['control']))
        self.assertEqual(proof['road']['contract'],preview.ROAD_CONTRACT)
        self.assertEqual(len(proof['road']['local_hulls']),81)
        self.assertEqual(proof['road']['poses_checked'],81)
        self.assertGreaterEqual(proof['road']['hull_cache_hits'],41)
        self.assertEqual(base,before);self.assertIs(m._road_validation_context,context)
        self.assertNotIn('contact',proof)

    def test_future_road_rejection_is_available_preference_and_keeps_actual_pass(self):
        m,a,c,control,road,base=self.fixture()
        origin=np.array([a.get_transform().location.x,a.get_transform().location.y])
        angle=math.radians(a.get_transform().rotation.yaw);forward=np.array([math.cos(angle),math.sin(angle)])
        original_lookup=road.get_waypoint
        def future_hole(location,project_to_road=False):
            if not project_to_road and np.dot(np.array([location.x,location.y])-origin,forward)>.73:return None
            return original_lookup(location,project_to_road)
        road.get_waypoint=future_hole
        proof=preview.certify_control_preview(m,a,base)
        self.assertTrue(proof['available']);self.assertFalse(proof['ok'])
        self.assertGreater(proof['road']['failure']['time_s'],.2)
        self.assertTrue(base['ok'])
        self.assertIsNone(proof['road']['planned_query_points'])
        self.assertEqual(len(proof['road']['local_hulls']),81)

    def test_unavailable_does_not_mutate_or_veto_the_actual_certificate(self):
        m,a,c,control,road,base=self.fixture();before=copy.deepcopy(base)
        m._progressive_execution_geometry=None
        proof=preview.certify_control_preview(m,a,base)
        self.assertFalse(proof['available']);self.assertFalse(proof['ok'])
        self.assertEqual(proof['reason'],'control_preview_unavailable')
        self.assertEqual(base,before);self.assertTrue(base['ok'])

    def test_uncertified_actual_prefix_and_tampered_base_model_fail_unavailable(self):
        m,a,c,control,road,base=self.fixture()
        for key in ('ok','contact','roi_support'):
            wrong=copy.deepcopy(base)
            if key=='ok':wrong[key]=False
            else:wrong[key]['ok']=False
            self.assertFalse(preview.certify_control_preview(m,a,wrong)['available'])
        model=copy.deepcopy(base['model']);model['branches'][0]['local_poses'][3][0]+=.01
        with self.assertRaises(ValueError):preview.extend_actual_command_prefix(model)

    def test_warm_actual_certificate_is_identical_before_and_after_preview(self):
        m,a,c,control,road,base=self.fixture()
        before=actual.certify_execution_prefix(m,c,a,(.48,.28),control,4)
        preview.certify_control_preview(m,a,base)
        after=actual.certify_execution_prefix(m,c,a,(.48,.28),control,4)
        self.assertEqual(before,after)

    def test_actual_point_two_record_equals_immutable_p18_reference_after_sampling_refactor(self):
        frozen=Path(__file__).resolve().parents[2]/'results/progressive_l2_20261117/policies/p18/l2_field/execution_prefix.py'
        if not frozen.is_file():self.skipTest('P18 frozen research artifact unavailable in this checkout')
        name='variants.progressive_l2.l2_field._p18_preview_test_reference'
        spec=importlib.util.spec_from_file_location(name,str(frozen));module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module;spec.loader.exec_module(module)
        m,a,c,control,*_=fixtures.PrefixTests().fixture()
        base=actual.certify_execution_prefix(m,c,a,(.48,.28),control,4)
        m._progressive_execution_prefix_road_cache=None
        reference=module._road(m,a,base['model'],(.4,.2),base['own_state'])
        m2,a2,c2,control2,*_=fixtures.PrefixTests().fixture()
        m2._progressive_execution_prefix_road_cache=None
        current=actual._road(m2,a2,base['model'],(.4,.2),base['own_state'])
        provenance=current['resolver'].pop('cache_context')
        self.assertEqual(provenance['contract'],actual.ROAD_CONTEXT_CACHE_CONTRACT)
        self.assertEqual(provenance['source'],'manager_road_validation_context')
        self.assertEqual(reference,current)


if __name__=='__main__':unittest.main()
