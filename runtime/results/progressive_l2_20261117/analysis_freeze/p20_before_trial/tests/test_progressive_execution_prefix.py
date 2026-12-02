"""Causal command/body prefix, own geometry and sampled bank-hull road tests."""
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from variants.progressive_l2.l2_field import execution_prefix as ep
from variants.progressive_l2.l2_field.execution_control import compute_control,DEFAULT_LIMITS,VERSION


def vector(values):return NS(x=float(values[0]),y=float(values[1]),z=float(values[2]))


class Road:
    def __init__(self):self.calls=0;self.accept=True;self.z=.1
    def get_waypoint(self,location,project_to_road=False):
        self.calls+=1
        if not self.accept and not project_to_road:return None
        wp=NS(road_id=1,section_id=0,lane_id=1,lane_type='Driving',lane_width=3.5,is_junction=False,
            transform=NS(location=NS(x=location.x,y=location.y,z=self.z)))
        wp.get_left_lane=lambda:None;wp.get_right_lane=lambda:None
        return wp


class PrefixTests(unittest.TestCase):
    def fixture(self,tilt=False):
        yaw=math.radians(37.);f=np.array([math.cos(yaw),math.sin(yaw),0.]);r=np.array([-f[1],f[0],0.]);u=np.array([0.,0.,1.])
        if tilt:
            pitch=.2;roll=-.1
            old=f.copy();f=math.cos(pitch)*f+math.sin(pitch)*u;u=-math.sin(pitch)*old+math.cos(pitch)*u
            old=r.copy();r=math.cos(roll)*r+math.sin(roll)*u;u=-math.sin(roll)*old+math.cos(roll)*u
        basis=np.array([r,f,u]);origin=np.array([100.,-25.,.1])
        pose=NS(location=vector(origin),rotation=NS(yaw=37.,pitch=math.degrees(.2) if tilt else 0.,roll=math.degrees(-.1) if tilt else 0.),
            get_forward_vector=lambda:vector(f),get_right_vector=lambda:vector(r),get_up_vector=lambda:vector(u))
        matrix=np.eye(4);matrix[:3,:3]=np.column_stack((f,r,u));matrix[:3,3]=origin
        pose.get_matrix=lambda:matrix.tolist()
        local=np.array([[-.8,1.4,.3],[.8,1.4,.3],[-.8,-1.4,.3],[.8,-1.4,.3]])
        world=local.dot(basis)+origin
        physical=NS(wheels=[NS(position=vector(p*100.),max_steer_angle=math.degrees(1.) if i<2 else 0.) for i,p in enumerate(world)],
            steering_curve=[NS(x=0.,y=1.),NS(x=20.,y=.9)])
        road=Road();snapshot=NS(frame=17,timestamp=NS(elapsed_seconds=3.4));world=NS(id=100,
            get_snapshot=lambda:snapshot,get_map=lambda:road)
        actor=NS(id=7,type_id='vehicle.test',get_transform=lambda:pose,get_physics_control=lambda:physical,
            get_velocity=lambda:vector(f+np.array([-.1*math.sin(yaw),.1*math.cos(yaw),0.])),
            get_angular_velocity=lambda:vector([0.,0.,math.degrees(.1)]),
            get_world=lambda:world)
        cached=(2.8,1.,[[0.,1.],[20.,.9]])
        geometry=ep.capture_execution_geometry(actor,cached,17,3.4)
        manager=NS(_progressive_execution_geometry=geometry,_progressive_execution_physics=cached,
            _current_timestamp=3.4,_current_ego_speed=1.,_ego_extent=lambda:(.4,.2),_nominal_steer=.1,
            _make_carla_location=lambda x,y,z:NS(x=x,y=y,z=z),
            _lane_type_is_driving=lambda wp:wp is not None and wp.lane_type=='Driving',
            _lane_boundary_allows=lambda *args:(False,{}),_adjacent_lane_valid=lambda *args:(False,'forbidden',None),
            _road_validation_context=(road,pose))
        candidate=NS(path=NS(points=np.column_stack((np.zeros(30),np.linspace(.1,3.,30)))),command_speed=1.2,
            backup_control=dict(steer=.1,throttle=0.,brake=1.))
        request=dict(version=VERSION,step=4,selected_step=4,geometry=candidate.path.points.tolist(),
            ego_speed_mps=1.,target_speed_mps=1.2,hold_s=.2,lookahead_seconds=.6,
            physics=ep._physics(cached),limits=copy.deepcopy(DEFAULT_LIMITS))
        control=dict(kind='prepared_L2_GEOMETRIC_ACCEL_V2',request=request,result=compute_control(request))
        return manager,actor,candidate,control,road,snapshot,physical

    @staticmethod
    def request():
        return dict(initial_forward_mps=2.,initial_actor_right_mps=.14,initial_yaw_rate_rad_s=.1,
            rear_to_actor_forward_m=1.4,rear_to_actor_right_m=0.,command=dict(steer=math.atan(.14),throttle=0.,brake=0.),
            physics=dict(wheelbase_m=2.8,maximum_steer_angle_rad=1.,steering_curve_kmh=[]),hold_s=.2,dt_s=.005,
            command_kind='prepared_L2_GEOMETRIC_ACCEL_V2')

    def test_full3d_world_wheel_capture_recovers_real_actor_local_axes(self):
        m,a,c,control,road,snapshot,physical=self.fixture(tilt=True)
        geometry=m._progressive_execution_geometry
        self.assertAlmostEqual(geometry['rear_to_actor_forward_m'],1.4,places=12)
        self.assertAlmostEqual(geometry['rear_to_actor_right_m'],0.,places=12)
        np.testing.assert_allclose(geometry['wheel_actor_right_forward_up_m'],
            [[-.8,1.4,.3],[.8,1.4,.3],[-.8,-1.4,.3],[.8,-1.4,.3]],atol=1e-12)
        self.assertEqual(geometry['capture_frame'],17)
        self.assertEqual(geometry['actor_basis_source'],'Transform.get_matrix columns right=1 forward=0 up=2')
        # Reproduce the tilted-transform PythonAPI helper failure without
        # weakening orthogonality: installation uses the proper matrix.
        a.get_transform().get_up_vector=lambda:vector(-np.array(a.get_transform().get_matrix())[:3,2])
        again=ep.capture_execution_geometry(a,m._progressive_execution_physics,17,3.4)
        np.testing.assert_allclose(again['actor_basis_right_forward_up'],geometry['actor_basis_right_forward_up'],atol=0.)

    def test_stale_origin_snapshot_or_wrong_physics_cannot_install(self):
        m,a,*_=self.fixture();cached=m._progressive_execution_physics
        with self.assertRaises(ValueError):ep.capture_execution_geometry(a,cached,16,3.4)
        with self.assertRaises(ValueError):ep.capture_execution_geometry(a,cached,17,3.)
        with self.assertRaises(ValueError):ep.capture_execution_geometry(a,(3.,1.,cached[2]),17,3.4)
        a.get_transform().location.x=0.
        with self.assertRaises(ValueError):ep.capture_execution_geometry(a,cached,17,3.4)

    def test_causal_raw_actor_velocity_and_angular_velocity_cached_only_this_frame(self):
        m,a,c,control,road,snapshot,physical=self.fixture()
        result=ep.capture_prefix_state(m,a,4);own=result['own_state']
        self.assertAlmostEqual(own['initial_yaw_rate_rad_s'],.1)
        self.assertAlmostEqual(own['initial_forward_mps'],1.)
        self.assertAlmostEqual(own['initial_actor_right_mps'],.1)
        with mock.patch.object(a,'get_velocity',side_effect=AssertionError('duplicate own read')):
            self.assertEqual(ep.capture_prefix_state(m,a,4),result)
        snapshot.frame=18
        a.get_velocity=lambda:vector([0.,0.,0.])
        self.assertEqual(ep.capture_prefix_state(m,a,5)['own_state']['world_frame'],18)
        # Episode identity is part of private state-cache provenance even
        # when an offline wrapper reuses frame/step/actor identifiers.
        a.get_world().id+=1;a.get_velocity=lambda:vector([1.,0.,0.])
        self.assertEqual(ep.capture_prefix_state(m,a,5)['own_state']['velocity_world_mps'],[1.,0.,0.])
        m._progressive_execution_geometry['actor_id']=99
        with self.assertRaises(ValueError):ep.capture_prefix_state(m,a,5)

    def test_thirty_branches_rigid_rear_circle_and_independent_body_yaw(self):
        request=self.request();model=ep.generate_prefixes(request)
        self.assertEqual(len(model['branches']),30);self.assertEqual(model,ep.generate_prefixes(request))
        for branch in model['branches']:
            self.assertEqual(len(branch['local_poses']),41);self.assertEqual(branch['local_poses'][0],[0.,0.,0.])
        branch=next(b for b in model['branches'] if b['profile']=='command8_nominal' and b['transition_s']==0. and b['residual_mode']=='held')
        k=.05;s=.4;theta=k*s
        expected=[(1-math.cos(theta))/k+1.4*math.sin(theta),math.sin(theta)/k+1.4*(math.cos(theta)-1),theta]
        np.testing.assert_allclose(branch['local_poses'][-1],expected,atol=2e-8,rtol=0.)
        self.assertGreater(branch['local_poses'][1][0],0.)
        tangent=math.atan2(branch['local_poses'][1][0],branch['local_poses'][1][1])
        self.assertGreater(abs(tangent-branch['local_poses'][1][2]),.01)

    def test_delayed_curvature_does_not_rotate_a_braked_standstill(self):
        request=self.request();request.update(initial_forward_mps=1.,initial_actor_right_mps=.14)
        request['command']=dict(steer=.2,throttle=0.,brake=1.)
        model=ep.generate_prefixes(request)
        branch=next(b for b in model['branches'] if b['profile']=='brake13_lower' and b['transition_s']==.2 and b['residual_mode']=='held')
        yaw=np.asarray(branch['local_poses'])[:,2]
        self.assertTrue(np.all(yaw[20:]==yaw[20]))

    def test_error_square_grows_from_zero_and_complete_hulls_are_retained(self):
        model=ep.generate_prefixes(self.request());times,hulls,corners,centers=ep.bank_body_hulls(model,(.4,.2))
        np.testing.assert_array_equal(hulls[0].min(axis=0),[-.2,-.4])
        np.testing.assert_array_equal(hulls[0].max(axis=0),[.2,.4])
        for i in (1,10,40):
            e=.04*times[i]/.2
            np.testing.assert_allclose(hulls[i].min(axis=0),corners[i].min(axis=0)-e,atol=1e-15)
            np.testing.assert_allclose(hulls[i].max(axis=0),corners[i].max(axis=0)+e,atol=1e-15)
        self.assertEqual(model['residual_envelope']['maximum_offset_m'],.04)

    def test_prepared_control_binds_geometry_speed_physics_and_exact_result(self):
        m,a,c,control,*_=self.fixture();result=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)
        self.assertTrue(result['road']['ok'],result)
        self.assertNotIn('ok',result)
        self.assertEqual(result['model']['request']['own_state_sha256'],result['own_state']['sha256'])
        for key in ('geometry','ego_speed_mps','target_speed_mps'):
            wrong=copy.deepcopy(control)
            if key=='geometry':wrong['request'][key][0][0]=.03
            else:wrong['request'][key]+=.1
            self.assertFalse(ep.certify_execution_prefix(m,c,a,(.48,.28),wrong,4)['road']['ok'])
        wrong=copy.deepcopy(control);wrong['result']['steer']+=.01
        self.assertFalse(ep.certify_execution_prefix(m,c,a,(.48,.28),wrong,4)['road']['ok'])

    def test_full_nav_longitudinal_domain_never_calls_a_pid_or_moving_controller(self):
        m,a,c,control,*_=self.fixture()
        domain=dict(kind='NAV_longitudinal_domain',steer=.1,domain=dict(throttle=[0,1],brake=[0,1],simultaneous=False),longitudinal_profiles=[-13,0,8])
        with mock.patch.object(ep,'compute_control',side_effect=AssertionError('NAV PID replay')):
            result=ep.certify_execution_prefix(m,c,a,(.48,.28),domain,4)
        self.assertTrue(result['road']['ok'],result)
        self.assertEqual(sorted(set(b['acceleration_mps2'] for b in result['model']['branches'])),[-13.,0.,8.])
        domain['longitudinal_profiles']=[-13,0,4]
        self.assertFalse(ep.certify_execution_prefix(m,c,a,(.48,.28),domain,4)['road']['ok'])

    def test_brake_command_is_exact_and_no_current_tracking_padding_is_added(self):
        m,a,c,control,*_=self.fixture()
        brake=dict(kind='exact_brake',command=dict(steer=.1,throttle=0.,brake=1.))
        result=ep.certify_execution_prefix(m,c,a,(.48,.28),brake,4)
        self.assertTrue(result['road']['ok'])
        self.assertEqual(result['road']['physical_extent'],[.4,.2])
        origin=np.asarray(result['road']['local_hulls'][0])
        np.testing.assert_array_equal(origin.max(axis=0),[.2,.4])
        brake['command']['steer']=.2
        self.assertFalse(ep.certify_execution_prefix(m,c,a,(.48,.28),brake,4)['road']['ok'])

    def test_road_lazy_fail_is_truthful_but_all_fortyone_hulls_exist(self):
        m,a,c,control,road,*_=self.fixture();road.accept=False
        result=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4);proof=result['road']
        self.assertFalse(proof['ok']);self.assertEqual(proof['poses_checked'],1)
        self.assertEqual(proof['query_requests'],1);self.assertIsNone(proof['planned_query_points'])
        self.assertEqual(len(proof['local_hulls']),41);self.assertEqual(len(proof['world_hulls']),41)
        self.assertEqual(proof['failure']['time_s'],0.)

    def test_exact_hull_cache_and_wrong_road_elevation(self):
        m,a,c,control,road,*_=self.fixture();context=m._road_validation_context
        first=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        warm=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertTrue(first['ok']);self.assertTrue(warm['ok']);self.assertEqual(warm['actual_raw_map_queries'],0)
        self.assertEqual(warm['hull_cache_hits'],41);self.assertIs(m._road_validation_context,context)
        m._current_timestamp=3.5;road.z=.7
        failed=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertFalse(failed['ok']);self.assertEqual(failed['reason'],'wrong_driving_surface_elevation')

    def test_roi_conservatively_contains_every_full_tracking_error_hull(self):
        m,a,c,control,*_=self.fixture()
        proof=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)
        roi=ep.execution_prefix_roi(m,a,(.48,.28),4)
        _,hulls,_,_=ep.bank_body_hulls(proof['model'],(.48,.28));points=np.vstack(hulls)
        self.assertTrue(np.all(points>=roi['bounds'][0]));self.assertTrue(np.all(points<=roi['bounds'][1]))

    def test_stable_bound_map_reuses_points_when_get_map_returns_new_wrappers(self):
        m,a,c,control,road,*_=self.fixture();world=a.get_world();calls=[]
        class Wrapper:
            def get_waypoint(self,*args,**kwargs):return road.get_waypoint(*args,**kwargs)
        def changing():
            wrapper=Wrapper();calls.append(wrapper);return wrapper
        world.get_map=changing
        first=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        warm=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertTrue(first['ok']);self.assertTrue(warm['ok'])
        self.assertEqual(calls,[],'Validated road context should not request another Map wrapper')
        self.assertEqual(warm['actual_raw_map_queries'],0);self.assertEqual(warm['hull_cache_hits'],41)
        self.assertEqual(warm['resolver']['cache_context']['source'],'manager_road_validation_context')

    def test_context_frame_actor_map_and_pose_cannot_cross_reuse(self):
        m,a,c,control,road,snapshot,_=self.fixture()
        first=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road'];self.assertTrue(first['ok'])
        replacement=Road();replacement.accept=False
        m._road_validation_context=(replacement,a.get_transform())
        failed=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertFalse(failed['ok']);self.assertGreater(failed['actual_raw_map_queries'],0)
        m._road_validation_context=(road,a.get_transform());snapshot.frame+=1
        next_frame=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertTrue(next_frame['ok']);self.assertGreater(next_frame['actual_raw_map_queries'],0)
        # Same map/pose/world frame, but another actual actor, has its own
        # point/hull-cache epoch after a legitimate new geometry capture.
        a.id+=1;m._progressive_execution_geometry=ep.capture_execution_geometry(a,m._progressive_execution_physics,
            snapshot.frame,snapshot.timestamp.elapsed_seconds)
        other=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertTrue(other['ok']);self.assertGreater(other['actual_raw_map_queries'],0)
        m._road_validation_context=(road,copy.copy(a.get_transform()))
        m._road_validation_context[1].rotation=NS(yaw=99.,pitch=0.,roll=0.)
        stale=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertFalse(stale['ok']);self.assertEqual(stale['reason'],'execution_prefix_unavailable')

    def test_world_change_rejects_stale_bound_map_without_reusing_its_points(self):
        m,a,c,control,road,*_=self.fixture()
        self.assertTrue(ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']['ok'])
        a.get_world().id+=1
        stale=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertFalse(stale['ok']);self.assertEqual(stale['reason'],'execution_prefix_unavailable')
        newmap=Road();m._road_validation_context=(newmap,a.get_transform())
        rebound=ep.certify_execution_prefix(m,c,a,(.48,.28),control,4)['road']
        self.assertTrue(rebound['ok']);self.assertGreater(rebound['actual_raw_map_queries'],0)


if __name__=='__main__':unittest.main()
