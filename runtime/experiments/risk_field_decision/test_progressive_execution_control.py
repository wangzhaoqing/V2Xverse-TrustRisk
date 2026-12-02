"""Physical mapping, same-frame inputs and stateless L2 control regressions."""
import copy
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch,Mock

import numpy as np

from variants.progressive_l2.l2_field.execution_control import (
    VERSION, HOLD_S, LOOKAHEAD_SECONDS, DEFAULT_LIMITS, compute_control,
    normalize_control,NATIVE_COMMAND_POSTPROCESS,SELECTED_POSTPROCESS_CONTEXT)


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

    def test_recorded_464_small_brake_is_final_zero_without_changing_speed_limiter(self):
        output=compute_control(self.request(speed=1.5181573829639883,target=1.499105184506126))
        self.assertEqual(VERSION,'L2_GEOMETRIC_ACCEL_V2')
        self.assertEqual(output['proof']['longitudinal']['raw_brake'],.011907624036163883)
        self.assertEqual(output['brake'],0.)
        self.assertEqual(output['throttle'],0.)
        proof=output['proof']['postprocess']
        self.assertEqual(proof['context'],SELECTED_POSTPROCESS_CONTEXT)
        self.assertEqual(proof['raw_control']['brake'],.011907624036163883)
        self.assertEqual(proof['normalized_control']['brake'],0.)
        self.assertTrue(proof['brake_deadband_applied']);self.assertTrue(proof['idempotent'])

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


class NativeOuterCommandTests(unittest.TestCase):
    """Run the real pinned inference AST from controller to VehicleControl.

    Model/perception work is outside this exact extracted contiguous path.
    Controller calls, ordered state overrides, actual float32 construction,
    record_applied_control and prev_control assignment are the original AST.
    No CARLA Client is created and no inference parent is modified/imported.
    """
    @classmethod
    def setUpClass(cls):
        import carla
        cls.carla=carla
        root=Path(__file__).resolve().parents[2]
        cls.path=root/NATIVE_COMMAND_POSTPROCESS['source_relative_path']
        raw=cls.path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=NATIVE_COMMAND_POSTPROCESS['source_sha256']:
            raise AssertionError('Pinned original outer command source changed')
        tree=ast.parse(raw.decode())
        function=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef)
                      and node.name=='generate_action_from_model_output')
        block=None;start=None;end=None
        for node in ast.walk(function):
            if not isinstance(node,ast.For):continue
            for index,item in enumerate(node.body):
                if (isinstance(item,ast.Assign) and isinstance(item.value,ast.Call)
                        and isinstance(item.value.func,ast.Attribute) and item.value.func.attr=='run_step'
                        and isinstance(item.targets[0],ast.Tuple)
                        and [v.id for v in item.targets[0].elts]==['steer','throttle','brake','meta_infos']):
                    block=node.body;start=index
            if block is node.body:
                end=next(index for index,item in enumerate(node.body) if index>start
                    and isinstance(item,ast.Expr) and isinstance(item.value,ast.Call)
                    and isinstance(item.value.func,ast.Attribute) and item.value.func.attr=='append'
                    and isinstance(item.value.func.value,ast.Name) and item.value.func.value.id=='control_all')
                break
        if block is None or end is None:raise AssertionError('Original complete controller-return path missing')
        wrapper=ast.parse('def real_outer(self, route_info, decision, step):\n    pass\n')
        prefix=ast.parse('ego_i=0\ncontrol_all=[]\nrisk_timestamp=0.\nego_actor=None\nmotionnet_waypoints=None\npredictions=[]\n').body
        wrapper.body[0].body=prefix+copy.deepcopy(block[start:end+1])+ast.parse('return control_all[0]').body
        ast.fix_missing_locations(wrapper)
        cls.bridge=NS(motionnet_passthrough=False,observe=Mock())
        namespace=dict(carla=carla,june_bridge=cls.bridge)
        exec(compile(wrapper,'<pinned_original_outer_controller_to_VehicleControl>','exec'),namespace)
        cls.real_outer=staticmethod(namespace['real_outer'])

    def run_outer(self,raw,context,passthrough=False):
        decision=(NS(control_mode=context['control_mode'],physical_execution=context['physical_execution'])
                  if context['decision_active'] or passthrough else None)
        self.bridge.motionnet_passthrough=passthrough
        controller=NS(run_step=Mock(return_value=(raw['steer'],raw['throttle'],raw['brake'],{})))
        recorder=NS(record_applied_control=Mock())
        infer=NS(controller=[controller],trust_risk_decision=[recorder],prev_control=[None],trust_risk_mode='perception')
        result=self.real_outer(infer,{},decision,24)
        controller.run_step.assert_called_once_with({})
        self.assertIs(infer.prev_control[0],result)
        if decision is None:recorder.record_applied_control.assert_not_called()
        else:recorder.record_applied_control.assert_called_once_with(
            steer=result.steer,throttle=result.throttle,brake=result.brake,control_step=24)
        return {key:float(getattr(result,key))for key in ['steer','throttle','brake']}

    def test_strict_threshold_boundaries_modes_and_normalization_idempotence_match_real_outer(self):
        contexts=[dict(decision_active=False,control_mode='off',physical_execution=False),
            dict(SELECTED_POSTPROCESS_CONTEXT),
            dict(decision_active=True,control_mode='emergency_brake',physical_execution=True),
            dict(decision_active=True,control_mode='hold',physical_execution=False),
            dict(decision_active=True,control_mode='recovery',physical_execution=False),
            dict(decision_active=True,control_mode='recovery',physical_execution=True)]
        for context in contexts:
            for brake in [0.,.05-1e-12,.05,.05+1e-12,.1-1e-12,.1,.1+1e-12,1.]:
                for throttle in [0.,.2,.75]:
                    with self.subTest(context=context,brake=brake,throttle=throttle):
                        raw=dict(steer=-.3,throttle=throttle,brake=brake)
                        normalized=normalize_control(raw,context)
                        final={key:normalized[key]for key in raw}
                        expected={key:float(np.float32(value))for key,value in final.items()}
                        self.assertEqual(self.run_outer(raw,context),expected)
                        self.assertEqual(self.run_outer(final,context),expected)
                        second=normalize_control(final,context)
                        self.assertEqual({key:second[key]for key in raw},final)
                        self.assertTrue(normalized['proof']['idempotent'])

    def test_recorded_464_raw_command_and_v2_final_command_produce_same_actual_vehicle_control(self):
        raw=dict(steer=.4511933657337392,throttle=0.,brake=.011907624036163883)
        normalized=normalize_control(raw,SELECTED_POSTPROCESS_CONTEXT)
        final={key:normalized[key]for key in raw}
        self.assertEqual(final['brake'],0.)
        self.assertEqual(self.run_outer(raw,SELECTED_POSTPROCESS_CONTEXT),
                         self.run_outer(final,SELECTED_POSTPROCESS_CONTEXT))
        self.assertEqual(self.run_outer(raw,SELECTED_POSTPROCESS_CONTEXT)['brake'],0.)

    def test_native_cutoff_is_brake_over_point_one_not_any_simultaneous_command(self):
        at=normalize_control(dict(steer=0.,throttle=.6,brake=.1))
        above=normalize_control(dict(steer=0.,throttle=.6,brake=.1+1e-12))
        self.assertEqual((at['throttle'],at['brake']),(.6,.1))
        self.assertEqual(above['throttle'],0.)
        tiny=normalize_control(dict(steer=0.,throttle=.6,brake=.05-1e-12))
        self.assertEqual((tiny['throttle'],tiny['brake']),(.6,0.))

    def test_passthrough_does_not_apply_decision_state_overrides(self):
        context=dict(decision_active=False,control_mode='hold',physical_execution=True)
        raw=dict(steer=.2,throttle=.5,brake=0.)
        final=normalize_control(raw,context)
        self.assertEqual(self.run_outer(raw,context,passthrough=True),
            {key:float(np.float32(final[key]))for key in raw})

if __name__=='__main__':
    unittest.main()
