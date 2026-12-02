"""NAV handoff models its actual steer without mutating native diagnostics."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from team_code.trustrisk import multilevel_decision as native
from variants.progressive_l2.l2_field.handoff import nominal_execution_candidate,NOMINAL_EXECUTION_SOURCE


class NominalExecutionTests(unittest.TestCase):
    def fixture(self,curvature=.025,speed=2.,target=2.):
        manager=native.MultiLevelDecisionManager({'mode':'perception','max_speed':8.})
        manager._current_ego_speed=speed;manager._current_timestamp=1.
        manager._current_ego_actor=NS(id=1,get_speed_limit=lambda:60.)
        manager._progressive_execution_physics=(2.87,math.radians(70.),[(0.,1.),(20.,.9)])
        scale=1.-.1*max(0.,speed)*3.6/20.
        manager._nominal_steer=math.atan(2.87*curvature)/(math.radians(70.)*scale)
        manager._nominal_curvature=math.tan(manager._nominal_steer*math.radians(70.)*scale)/2.87
        geometry=native.curvature_path(np.linspace(.4,4.,10),manager._nominal_curvature)
        path=native.PathCandidate('keep',geometry);path.nominal_speed=target
        selected=manager._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        return manager,selected

    def test_dense_nav_circle_preserves_actual_steer_and_unchanged_native_arrays(self):
        manager,selected=self.fixture()
        originals=[selected.waypoints.copy(),selected.path.points.copy()]+[p.copy() for p in selected.execution_bounds]
        candidate=nominal_execution_candidate(manager,native,selected,manager._current_ego_actor)
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.command_speed,selected.command_speed)
        self.assertEqual(candidate.waypoints.shape,(10,2))
        self.assertGreater(len(candidate.path.points),50)
        proof=candidate.nominal_execution_proof
        self.assertEqual(proof['execution_source'],NOMINAL_EXECUTION_SOURCE)
        self.assertFalse(proof['controller_input_xy_is_execution_rollout'])
        self.assertEqual(proof['nominal_steer'],manager._nominal_steer)
        self.assertEqual(proof['nominal_curvature'],manager._nominal_curvature)
        for actual,old in zip([selected.waypoints,selected.path.points]+selected.execution_bounds,originals):
            np.testing.assert_array_equal(actual,old)
        np.testing.assert_array_equal(proof['raw_native_xy'],selected.waypoints)
        self.assertEqual(candidate.kinematic_proof['slow_response_latency_s'],0.)

    def test_coarse_chord_false_initial_heading_is_not_reused_for_nav_execution(self):
        manager,selected=self.fixture(curvature=.07,speed=1.,target=1.)
        selected.path.points=native.curvature_path(np.linspace(1.,10.,10),manager._nominal_curvature).astype(np.float32)
        self.assertGreater(abs(math.degrees(math.atan2(selected.path.points[0,0],selected.path.points[0,1]))),1.)
        candidate=nominal_execution_candidate(manager,native,selected,manager._current_ego_actor)
        self.assertIsNotNone(candidate)
        self.assertLess(candidate.kinematic_proof['initial_tangent_error_deg'],.1)

    def test_native_speed_may_not_be_silently_lowered_to_make_handoff_pass(self):
        manager,selected=self.fixture(curvature=.2,speed=2.,target=4.)
        selected.command_speed=4.
        self.assertIsNone(nominal_execution_candidate(manager,native,selected,manager._current_ego_actor))

    def test_mismatched_actual_nav_mapping_is_invalid(self):
        manager,selected=self.fixture();manager._nominal_curvature+=.001
        with self.assertRaisesRegex(ValueError,'differs from actual NAV'):
            nominal_execution_candidate(manager,native,selected,manager._current_ego_actor)

    def test_complete_support_covers_fast_plus_one_hold_speed(self):
        manager,selected=self.fixture(curvature=0.,speed=6.,target=8.)
        candidate=nominal_execution_candidate(manager,native,selected,manager._current_ego_actor)
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.command_speed,8.)
        self.assertEqual(candidate.nominal_execution_proof['fast_target_speed_mps'],9.6)
        self.assertGreater(candidate.geometry_support_m,19.2)
        self.assertFalse(candidate.endpoint_overrun)


if __name__=='__main__':unittest.main()
