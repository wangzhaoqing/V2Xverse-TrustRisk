"""Execute the real derived navigation wrapper and its outer speed observer.

No CARLA client is created. Only actor/agent/controller inputs are doubles;
navigation staging, installation, same-frame selection, geometry execution,
navigation logging and the frozen outer speed observer execute real code.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from variants.progressive_l2.l2_field import progressive_staging


ROOT=Path(__file__).resolve().parents[2]
FROZEN=ROOT/'results/trustrisk_main_completion_r4_20261028_021930/freeze/runtime'
POLICY=Path(__file__).resolve().parent/'variants/progressive_l2/l2_field'
NAVIGATION_SHA='ce8cd8e0115876d499806dae918e345bc7a526ad53072da03b6e1ab855b003a6'


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OriginalController:
    """Expose the original control that the derived branch must supersede."""
    def __init__(self):
        self.config={'max_speed':8.}
        self.preview_calls=[]
        self.calls=[]
        self.original_output=(.72,.75,0.,{1:'speed: 1.00, target_speed: 1.10, angle: 0.30'})

    def preview_nominal(self,target,speed,actor):
        self.preview_calls.append((target,speed,actor))
        self._ego_steering_physics=(2.8711286,math.radians(70.),
            [(0.,1.),(20.,.9),(60.,.8),(120.,.7)])
        return 0.,0.

    def run_step(self,route_info):
        self.calls.append(copy.deepcopy(route_info))
        return self.original_output


class ProgressiveNavigationTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory=Path(temporary.name)
        template=FROZEN/'navigation_control.py'
        self.assertEqual(hashlib.sha256(template.read_bytes()).hexdigest(),NAVIGATION_SHA)
        shutil.copyfile(str(template),str(self.directory/'navigation_control.py'))
        progressive_staging.stage_navigation(self.directory)
        self.navigation=load_module('tested_progressive_navigation',self.directory/'navigation_control.py')
        self.execution=load_module('tested_progressive_execution',POLICY/'execution_control.py')
        # The runtime uses this import name. Bind the real policy module while
        # avoiding mutation of the canonical l2_field package in other tests.
        self.execution_geometry=dict(source='explicit_mock_own_geometry',actor_id=3,frame=9)
        self.capture_geometry=lambda actor,physics,frame,timestamp:self.execution_geometry
        modules=patch.dict(sys.modules,{'l2_field.execution_control':self.execution,
            'l2_field.execution_prefix':NS(capture_execution_geometry=self.capture_geometry)})
        modules.start();self.addCleanup(modules.stop)
        route=self.directory/'navigation_route.json'
        route.write_text(json.dumps(dict(accepted=True,
            gps_scope='native_interpolation_public_route',
            gps_route=[dict(lat=0.,lon=-float(x)) for x in range(31)])))
        environment=patch.dict(os.environ,dict(TRUSTRISK_NAV_ROUTE=str(route),
            TRUSTRISK_RSU_TRACE=str(self.directory/'M2_C0_timing.jsonl'),
            TRUSTRISK_METHOD_LABEL='M2'))
        environment.start();self.addCleanup(environment.stop)
        self.controller=OriginalController()
        manager=NS(step=lambda *args,**kwargs:NS(level=2,state='REPLAN',command_speed=1.1,planner_dt=.2))
        self.agent=NS(step=24,infer=NS(controller=[self.controller],trust_risk_decision=[manager]),
            _route_planner=NS(mean=np.zeros(2),scale=np.ones(2)),
            _nav_observations={0:(np.zeros(2),np.eye(2),24)})
        s=np.linspace(0.,20.,201);curvature=-.08
        self.geometry=np.column_stack(((1.-np.cos(curvature*s))/curvature,
                                        np.sin(curvature*s)/curvature)).tolist()
        self.pending=dict(step=24,gate='selected',contract='field_continuous_collision_v1',
            final='field_progressive_test+cap_1.10',speed=1.1,
            candidates=[dict(gate='accepted',path='field_progressive_test+cap_1.10',geometry=self.geometry)])
        self.agent._l2_field_session=NS(pending=self.pending)
        self.actor=NS(id=3,get_world=lambda:NS(get_snapshot=lambda:NS(
            frame=9,timestamp=NS(elapsed_seconds=.5))))
        self.navigation.install(self.agent,self.actor)
        self.request=dict(version=self.execution.VERSION,step=24,selected_step=24,
            geometry=self.geometry,ego_speed_mps=1.,target_speed_mps=1.1,
            hold_s=self.execution.HOLD_S,lookahead_seconds=self.execution.LOOKAHEAD_SECONDS,
            limits=dict(self.execution.DEFAULT_LIMITS),physics=dict(
                wheelbase_m=self.controller._ego_steering_physics[0],
                maximum_steer_angle_rad=self.controller._ego_steering_physics[1],
                steering_curve_kmh=[list(p) for p in self.controller._ego_steering_physics[2]]))
        self.pending['candidates'][0]['execution_prefix']=self.prefix(dict(
            kind='prepared_L2_GEOMETRIC_ACCEL_V1',request=copy.deepcopy(self.request),
            result=self.execution.compute_control(self.request)))
        # Use the actual frozen observer, installed in the production order:
        # original controller -> derived navigation -> outer speed audit.
        self.speed_probe=load_module('tested_outer_speed_probe',FROZEN/'speed_probe.py')
        self.speed_probe.install(self.agent)
        self.waypoints=np.column_stack((np.zeros(10),-np.linspace(.1,2.,10)))
        manager.step(raw_waypoints=self.waypoints)

    def route_info(self,**overrides):
        value=dict(speed=1.,target=[0.,-10.],waypoints=self.waypoints,
            trust_risk_waypoint_steer=True,trust_risk_physical_execution=True,
            trust_risk_command_speed=1.1)
        value.update(overrides)
        return value

    def prefix(self,control,ok=True):
        return dict(contract='causal_rear_axle_execution_prefix_v1',ok=ok,
            model=dict(input_sha256='test_prefix_model_sha256'),control=control)

    def records(self):
        nav=[json.loads(line) for line in (self.directory/'M2_C0_navigation_control.jsonl').read_text().splitlines()]
        speed=[json.loads(line) for line in (self.directory/'M2_C0_speed_audit.jsonl').read_text().splitlines()]
        return nav[-1],speed[-1]

    def assert_actual_log(self,output,nav,speed):
        actual=dict(steer=float(output[0]),throttle=float(output[1]),brake=float(output[2]))
        self.assertEqual(speed['returned_control'],actual)
        self.assertEqual(nav['applied_steer'],actual['steer'])
        self.assertEqual(nav['throttle'],actual['throttle'])
        self.assertEqual(nav['brake'],actual['brake'])

    def test_selected_same_frame_geometry_changes_real_control_before_outer_audits(self):
        output=self.controller.run_step(self.route_info())
        nav,speed=self.records()
        self.assertEqual(len(self.controller.calls),1)
        self.assertEqual(nav['authority'],'SELECTED_LATERAL')
        self.assertEqual(nav['execution_controller'],self.execution.VERSION)
        self.assertFalse(nav['longitudinal_unchanged'])
        self.assertEqual(nav['original_steer'],.72)
        self.assertEqual(nav['original_throttle'],.75)
        self.assertLess(output[0],0.)
        self.assertAlmostEqual(output[1],.1/(8.*.2))
        self.assertEqual(output[2],0.)
        proof=nav['progressive_control']
        self.assertEqual(proof['request']['geometry'],self.geometry)
        self.assertEqual(proof['request']['step'],24)
        self.assertEqual(proof['request']['selected_step'],24)
        self.assertEqual(proof['request']['ego_speed_mps'],1.)
        self.assertEqual(proof['request']['target_speed_mps'],1.1)
        self.assertEqual(proof['result'],self.execution.compute_control(proof['request']))
        self.assertEqual(nav['own_physics'],proof['request']['physics'])
        self.assertEqual(nav['execution_prefix_control_binding']['kind'],'prepared_L2_GEOMETRIC_ACCEL_V1')
        self.assertTrue(nav['execution_prefix_control_binding']['matched'])
        self.assert_actual_log(output,nav,speed)

    def test_inactive_and_handoff_use_nominal_nav_and_original_longitudinal(self):
        for gate in ('inactive','handoff'):
            self.pending['gate']=gate
            if gate=='handoff':
                self.pending['handoff']=dict(candidate=dict(execution_prefix=self.prefix(dict(
                    kind='NAV_longitudinal_domain',steer=0.,
                    domain=dict(throttle=[0.,1.],brake=[0.,1.],simultaneous=False),
                    longitudinal_profiles=[-13.,0.,8.]))))
            output=self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False))
            nav,speed=self.records()
            self.assertEqual(output[:3],(0.,.75,0.))
            self.assertEqual(nav['authority'],'NAV_PP_V1')
            self.assertTrue(nav['longitudinal_unchanged'])
            self.assertNotIn('progressive_control',nav)
            if gate=='handoff':self.assertEqual(nav['execution_prefix_control_binding']['kind'],'NAV_longitudinal_domain')
            self.assert_actual_log(output,nav,speed)

    def test_nonselected_lateral_and_emergency_brake_steer_keep_original_controller(self):
        self.pending['gate']='field_emergency'
        output=self.controller.run_step(self.route_info())
        nav,speed=self.records()
        self.assertEqual(output[:3],(.72,.75,0.))
        self.assertEqual(nav['authority'],'SELECTED_LATERAL')
        self.assertNotIn('execution_controller',nav)
        self.assert_actual_log(output,nav,speed)
        output=self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False,
                                                        trust_risk_brake_steer=.72))
        nav,speed=self.records()
        self.assertEqual(output[:3],(.72,.75,0.))
        self.assertEqual(nav['authority'],'SELECTED_BRAKE_STEER')
        self.assert_actual_log(output,nav,speed)

    def test_stale_selected_geometry_is_rejected_before_output_or_logging(self):
        self.pending['step']=20
        with self.assertRaisesRegex(RuntimeError,'current selected execution geometry'):
            self.controller.run_step(self.route_info())
        self.assertFalse((self.directory/'M2_C0_navigation_control.jsonl').exists())
        self.assertFalse((self.directory/'M2_C0_speed_audit.jsonl').exists())

    def test_selected_requires_actual_lateral_authority_and_unambiguous_geometry(self):
        with self.assertRaisesRegex(RuntimeError,'lacks actual lateral authority'):
            self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False))
        self.pending['candidates'].append(copy.deepcopy(self.pending['candidates'][0]))
        with self.assertRaisesRegex(RuntimeError,'current selected execution geometry'):
            self.controller.run_step(self.route_info())

    def test_stale_nominal_sensor_observation_is_rejected(self):
        self.agent._nav_observations[0]=(np.zeros(2),np.eye(2),20)
        with self.assertRaisesRegex(RuntimeError,'Stale GNSS/compass'):
            self.controller.run_step(self.route_info())
        self.assertEqual(len(self.controller.calls),0)

    def test_selected_requires_exact_prepared_control_geometry_and_current_speed(self):
        for mutation in ('missing','result','geometry','speed'):
            with self.subTest(mutation=mutation):
                candidate=self.pending['candidates'][0]
                previous=copy.deepcopy(candidate['execution_prefix'])
                if mutation=='missing':del candidate['execution_prefix']
                elif mutation=='result':candidate['execution_prefix']['control']['result']['steer']+=.001
                elif mutation=='geometry':candidate['execution_prefix']['control']['request']['geometry'][5][0]+=.001
                speed=1.1 if mutation=='speed' else 1.
                with self.assertRaisesRegex(RuntimeError,'prepared execution prefix'):
                    self.controller.run_step(self.route_info(speed=speed))
                candidate['execution_prefix']=previous
        self.assertEqual(len(self.controller.calls),4)
        self.assertFalse((self.directory/'M2_C0_navigation_control.jsonl').exists())

    def test_later_final_candidate_uses_its_own_prepared_control_after_preview_search(self):
        first=copy.deepcopy(self.pending['candidates'][0]);first['gate']='certified';first['path']='earlier_core_safe'
        first['execution_prefix']['model']['input_sha256']='earlier_model'
        request=first['execution_prefix']['control']['request'];request['target_speed_mps']=.3
        first['execution_prefix']['control']['result']=self.execution.compute_control(request)
        self.pending['candidates'].insert(0,first)
        self.pending['selected_candidate_index']=1
        self.pending['control_preview_selection']=dict(first_core_safe_index=0,selected_index=1,
            attempted_indices=[0,1],reason='first_preview_pass')
        output=self.controller.run_step(self.route_info());nav,speed=self.records()
        self.assertEqual(nav['progressive_control']['request']['target_speed_mps'],1.1)
        self.assertEqual(nav['execution_prefix_control_binding']['model_input_sha256'],'test_prefix_model_sha256')
        self.assertAlmostEqual(output[1],.1/1.6);self.assertEqual(output[2],0.)
        self.assert_actual_log(output,nav,speed)

    def test_handoff_checks_final_once_run_pid_output_against_declared_domain(self):
        self.pending['gate']='handoff'
        self.pending['handoff']=dict(candidate=dict(execution_prefix=self.prefix(dict(
            kind='NAV_longitudinal_domain',steer=0.,
            domain=dict(throttle=[0.,1.],brake=[0.,1.],simultaneous=False),
            longitudinal_profiles=[-13.,0.,8.]))))
        self.controller.original_output=(.72,.6,.2,{})
        with self.assertRaisesRegex(RuntimeError,'certified execution domain'):
            self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False))
        self.assertEqual(len(self.controller.calls),1)
        self.controller.original_output=(.72,.6,0.,{})
        output=self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False))
        self.assertEqual(len(self.controller.calls),2)
        nav,speed=self.records();self.assertEqual(output[:3],(0.,.6,0.))
        self.assertEqual(nav['execution_prefix_control_binding']['actual_control'],
                         dict(steer=0.,throttle=.6,brake=0.))
        self.assert_actual_log(output,nav,speed)

    def test_emergency_false_prefix_is_logged_but_its_actual_command_must_match(self):
        self.pending['gate']='field_emergency'
        self.pending['emergency_candidate']=dict(execution_prefix=self.prefix(dict(
            kind='exact_brake',command=dict(steer=.72,throttle=0.,brake=1.)),ok=False))
        self.controller.original_output=(.72,0.,1.,{})
        output=self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False,
            trust_risk_brake_steer=.72))
        nav,speed=self.records();self.assertEqual(output[:3],(.72,0.,1.))
        self.assertEqual(nav['execution_prefix_control_binding']['kind'],'exact_brake')
        self.assert_actual_log(output,nav,speed)
        self.controller.original_output=(.72,.75,0.,{})
        with self.assertRaisesRegex(RuntimeError,'emergency control differs'):
            self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False,
                trust_risk_brake_steer=.72))
        self.controller.original_output=(.72,0.,1.,{})
        self.pending['emergency_candidate']['execution_prefix']['model']=None
        self.controller.run_step(self.route_info(trust_risk_waypoint_steer=False,
            trust_risk_brake_steer=.72))
        nav,_=self.records()
        self.assertIsNone(nav['execution_prefix_control_binding']['model_input_sha256'])

    def test_install_is_idempotent_and_frozen_template_is_untouched(self):
        wrapped=self.controller.run_step
        self.navigation.install(self.agent,self.actor)
        self.assertIs(self.controller.run_step,wrapped)
        self.assertEqual(len(self.controller.preview_calls),1)
        identity=json.loads((self.directory/'M2_C0_navigation_control.identity.json').read_text())
        self.assertEqual(identity['physics'][0],2.8711286)
        self.assertEqual(identity['execution_geometry'],self.execution_geometry)
        self.assertEqual(hashlib.sha256((FROZEN/'navigation_control.py').read_bytes()).hexdigest(),NAVIGATION_SHA)

    def test_tilted_install_uses_correct_matrix_even_when_up_vector_helper_is_wrong(self):
        import carla
        from variants.progressive_l2.l2_field import execution_prefix
        transform=carla.Transform(carla.Location(x=-200.501968,y=95.014503,z=.050238),
            carla.Rotation(pitch=.627141,yaw=5.080410,roll=-.093323))
        matrix=np.asarray(transform.get_matrix(),dtype=float)
        # Deliberately preserve the observed old-client helper failure. The
        # correct full transform is the installation coordinate authority.
        up=matrix[:3,2].copy();up[2]*=-1.
        wrong=NS(x=up[0],y=up[1],z=up[2])
        tilted=NS(location=transform.location,rotation=transform.rotation,
            get_matrix=transform.get_matrix,get_right_vector=transform.get_right_vector,
            get_forward_vector=transform.get_forward_vector,get_up_vector=lambda:wrong)
        local=np.array([[1.4775334,-.78213,.32108],[1.4775334,.78213,.32108],
                        [-1.3935978,-.78213,.32108],[-1.3935978,.78213,.32108]])
        world=local.dot(matrix[:3,:3].T)+matrix[:3,3]
        wheels=[NS(position=NS(x=100.*p[0],y=100.*p[1],z=100.*p[2]),
                   max_steer_angle=70. if i<2 else 0.) for i,p in enumerate(world)]
        actor=NS(id=3,type_id='vehicle.lincoln.mkz2017',get_transform=lambda:tilted,
            get_world=self.actor.get_world,get_physics_control=lambda:NS(wheels=wheels,
                steering_curve=[NS(x=x,y=y) for x,y in [(0.,1.),(20.,.9),(60.,.8),(120.,.7)]]))
        controller=OriginalController()
        agent=NS(step=24,infer=NS(controller=[controller],trust_risk_decision=self.agent.infer.trust_risk_decision),
            _route_planner=self.agent._route_planner,_nav_observations=self.agent._nav_observations)
        with patch.dict(sys.modules,{'l2_field.execution_prefix':execution_prefix}):
            self.navigation.install(agent,actor)
        geometry=controller._ego_execution_geometry
        expected_basis=matrix[:3,[1,0,2]].T
        self.assertTrue(np.allclose(geometry['actor_basis_right_forward_up'],expected_basis,atol=1e-12,rtol=0.))
        self.assertAlmostEqual(geometry['rear_to_actor_forward_m'],1.3935978,places=6)
        self.assertAlmostEqual(geometry['front_axle_actor_right_forward_up_m'][1],1.4775334,places=6)
        self.assertGreater(abs(float(expected_basis[1].dot(up))),.01)
        self.assertEqual(len(controller.preview_calls),1)
        self.assertEqual(controller.calls,[])
        identity=json.loads((self.directory/'M2_C0_navigation_control.identity.json').read_text())
        self.assertEqual(identity['execution_geometry'],geometry)


if __name__=='__main__':
    unittest.main()
