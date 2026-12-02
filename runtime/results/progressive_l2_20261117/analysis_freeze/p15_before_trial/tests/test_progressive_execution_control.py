"""Physical mapping, same-frame inputs and stateless L2 control regressions."""
import copy
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from variants.progressive_l2.l2_field.execution_control import (
    VERSION, HOLD_S, LOOKAHEAD_SECONDS, DEFAULT_LIMITS, compute_control)


class ProgressiveExecutionControlTests(unittest.TestCase):
    def request(self, curvature=0., speed=2., target=4.):
        s=np.linspace(0., 20., 201)
        geometry=(np.column_stack(((1.-np.cos(curvature*s))/curvature,
                                    np.sin(curvature*s)/curvature)) if curvature else
                  np.column_stack((np.zeros_like(s),s)))
        return dict(version=VERSION,step=24,selected_step=24,geometry=geometry.tolist(),
            ego_speed_mps=speed,target_speed_mps=target,hold_s=HOLD_S,
            lookahead_seconds=LOOKAHEAD_SECONDS,limits=copy.deepcopy(DEFAULT_LIMITS),
            physics=dict(wheelbase_m=2.8711286,maximum_steer_angle_rad=math.radians(70.),
                         steering_curve_kmh=[[0.,1.],[20.,.9],[60.,.8],[120.,.7]]))

    def test_straight_geometry_steers_straight_and_is_replayable_without_state(self):
        request=self.request(); frozen=copy.deepcopy(request)
        first=compute_control(request)
        self.assertEqual(first['steer'],0.)
        self.assertEqual(first['throttle'],.75)
        self.assertEqual(first['brake'],0.)
        self.assertEqual(request,frozen)
        self.assertEqual(first,compute_control(json.loads(json.dumps(request))))
        self.assertEqual(first,compute_control(first['proof']['request']))

    def test_constant_radius_uses_physical_feedforward_without_double_curvature(self):
        for curvature in (-.08,.08):
            output=compute_control(self.request(curvature))
            actual=output['proof']['steering']['executed_curvature_inv_m']
            # A .1 m polygonal chord interpolation differs slightly from the
            # analytic circle. It must remain within .2%, not double curvature.
            self.assertAlmostEqual(actual,curvature,delta=1.5e-4)
            self.assertAlmostEqual(output['proof']['steering']['feedback_curvature_inv_m'],0.,delta=1.5e-4)
            self.assertEqual(np.sign(output['steer']),np.sign(curvature))

    def test_speed_mapping_uses_kmh_and_actual_wheelbase(self):
        request=self.request(.08,speed=8.,target=8.)
        output=compute_control(request);proof=output['proof']['steering']
        self.assertEqual(proof['curve_query_kmh'],28.8)
        self.assertAlmostEqual(proof['steering_scale'],.878)
        expected=math.atan(request['physics']['wheelbase_m']*.08)/(math.radians(70.)*.878)
        self.assertAlmostEqual(output['steer'],expected,delta=1e-4)

    def test_small_target_error_cannot_reuse_old_pid_integral_or_saturate_throttle(self):
        output=compute_control(self.request(speed=1.0142519002512922,target=1.328461167746025))
        self.assertLess(output['throttle'],.2)
        proof=output['proof']['longitudinal']
        self.assertFalse(proof['integral_state_used'])
        self.assertAlmostEqual(proof['assumed_held_speed_upper_mps'],proof['target_speed_mps'])
        nearly=compute_control(self.request(speed=.29,target=.3))
        self.assertLess(nearly['throttle'],.007)

    def test_low_target_controls_equal_previous_cap_for_all_speed_error_branches(self):
        # Compare the one-parameter policy change, including signed speeds,
        # small positive errors, equality, deceleration and mandatory stop.
        # Proof request metadata must name its cap; physical control and the
        # steering/longitudinal calculations must remain exactly identical.
        for target in (0., .05, .1, .2, .3):
            for speed in (-.0002, 0., .1, .29, .3, 1., 4.):
                with self.subTest(target=target,speed=speed):
                    new=compute_control(self.request(.08,speed=speed,target=target))
                    with patch.dict(DEFAULT_LIMITS,max_throttle=.35):
                        old=compute_control(self.request(.08,speed=speed,target=target))
                    self.assertEqual({k:new[k] for k in ('steer','throttle','brake')},
                                     {k:old[k] for k in ('steer','throttle','brake')})
                    self.assertEqual(new['proof']['steering'],old['proof']['steering'])
                    self.assertEqual(new['proof']['longitudinal'],old['proof']['longitudinal'])

    def test_large_positive_error_can_use_existing_native_throttle_upper_limit(self):
        output=compute_control(self.request(speed=2.,target=8.))
        self.assertEqual((output['throttle'],output['brake']),(.75,0.))
        proof=output['proof']['longitudinal']
        # Only the actuator cap changes. The original engineering fast gain,
        # one-held-step clock and speed-error limiter remain frozen.
        self.assertEqual(HOLD_S,.2)
        self.assertEqual(DEFAULT_LIMITS,dict(maximum_speed_mps=8.,max_throttle=.75,
            maximum_deceleration_mps2=3.,throttle_acceleration_upper_mps2=8.,
            brake_deceleration_nominal_mps2=8.))
        self.assertEqual(proof['assumed_held_acceleration_upper_mps2'],6.)
        self.assertAlmostEqual(proof['assumed_held_speed_upper_mps'],3.2)
        self.assertLessEqual(proof['assumed_held_speed_upper_mps'],2.+8.*.2)

    def test_brake_and_throttle_are_exclusive_and_stop_is_full_brake(self):
        decelerate=compute_control(self.request(speed=4.,target=2.))
        self.assertEqual(decelerate['throttle'],0.)
        self.assertEqual(decelerate['brake'],3./8.)
        self.assertEqual(compute_control(self.request(speed=2.,target=0.))['brake'],1.)
        equal=compute_control(self.request(speed=2.,target=2.))
        self.assertEqual((equal['throttle'],equal['brake']),(0.,0.))

    def test_low_speed_steering_uses_spatial_curve_instead_of_tiny_timed_waypoints(self):
        output=compute_control(self.request(-.08,speed=0.,target=.3))
        proof=output['proof']['steering']
        self.assertGreater(proof['lookahead_m'],1.)
        self.assertLess(output['steer'],-.1)
        negative=compute_control(self.request(speed=-.0002,target=.3))
        self.assertEqual(negative['proof']['longitudinal']['ego_speed_mps'],0.)
        self.assertEqual(negative['proof']['longitudinal']['raw_ego_speed_mps'],-.0002)

    def test_same_frame_clock_and_policy_parameters_are_required(self):
        for key,value in (('selected_step',20),('step',True),('hold_s',.05),('lookahead_seconds',.2)):
            request=self.request();request[key]=value
            with self.assertRaises(ValueError):compute_control(request)
        request=self.request();request['limits']['max_throttle']=.35
        with self.assertRaises(ValueError):compute_control(request)

    def test_invalid_or_coarse_geometry_and_physics_fail_closed(self):
        for geometry in ([[0.,0.],[0.,10.],[0.,20.]],[[0.,0.],[0.,-.1],[0.,-.3]],
                         [[0.,0.],[0.,.1],[float('nan'),.3]]):
            request=self.request();request['geometry']=geometry
            with self.assertRaises(ValueError):compute_control(request)
        request=self.request();request['physics']['wheelbase_m']=0.
        with self.assertRaises(ValueError):compute_control(request)


if __name__=='__main__':
    unittest.main()
