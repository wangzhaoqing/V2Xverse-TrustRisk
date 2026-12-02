"""Physical-clock, route-support and steering regressions for the L2 lattice."""
import math
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from team_code.trustrisk import multilevel_decision as native
from variants.progressive_l2.l2_field.lattice import (
    extended_reference, frenet_geometry, make_candidate, generate, _own_limits,
    L2_MOVING_LATERAL_LIMIT_MPS2, LATERAL_COMFORT_REFERENCE_MPS2)


# Portable own-state/public-route fixture from P9 RTV_Q08/C0 step336.
# Full raw-source identities and local-map/contact/road results are kept in
# diagnostics/p10_rtv_original_lateral4_probe.json, not used to choose online.
RTV336 = json.loads(r'''{"reference":[[0.1520516696364147,0.22269314965256334],[0.20537454822977919,0.46694030033914563],[0.25939872261102814,0.7109938259652357],[0.33894801963904675,0.9479999637388298],[0.41849731666706824,1.1850061015123954],[0.49804661369510395,1.4220122392859624],[0.5975814975384519,1.6510760444467953],[0.702413271280512,1.878034849550489],[0.807245045022572,2.1049936546541828],[0.9254045086303722,2.32489225743079],[1.0542827594322641,2.539112696395522],[1.183161010234156,2.7533331353602537],[1.319199016452111,2.962696781987315],[1.4705918235990416,3.161644558914247],[1.6219846307459693,3.360592335841207],[1.7750128065969109,3.5581506140374315],[1.9468992254913435,3.739685897108388],[2.118785644385779,3.9212211801793173],[2.2906720632801973,4.102756463250273],[2.477805651410905,4.268225939552475],[2.668074308001778,4.430392022070079],[2.8583429645926537,4.592558104587655],[3.058002642882944,4.742431706058146],[3.2644875524542174,4.883371346043996],[3.470972462025505,5.024310986029848],[3.6820122097238306,5.1577457754179905],[3.9023533088960547,5.275855046923567],[4.1226944080682655,5.393964318429142],[4.343923854900345,5.510179824099508],[4.575606785650692,5.60411075403705],[4.807289716401037,5.698041683974593],[5.038972647151386,5.791972613912107],[5.27785693801722,5.864997772753318],[5.518238055636519,5.933677597244159],[5.758619173255814,6.002357421735028],[6.0024396714149875,6.055999682571262],[6.248776170419016,6.098641554697543],[6.495112669423059,6.141283426823826],[6.742214258068093,6.17838365357706],[6.990889730144646,6.204084034654041],[7.239565202221215,6.229784415731024],[7.488240674297765,6.255484796808034],[7.736916146374318,6.281185177885015],[7.985591618450873,6.306885558961997],[8.234267090527423,6.3325859400390065],[8.482942562603977,6.358286321115989],[8.731630122462112,6.383869464958065],[8.9803179633686,6.409449882962258],[9.229005804275092,6.435030300966423],[9.477693645181581,6.460610718970616],[9.726381867427495,6.486187429389224],[9.975070098613273,6.511764052889791],[10.223758329799049,6.537340676390358],[10.472446560984825,6.562917299890925],[10.721134792170613,6.588493923391379],[10.969823023356398,6.614070546891861],[11.218511254542186,6.639647170392315],[11.46719948572797,6.665223793892797],[11.715887716913747,6.690800417393364],[11.964575948099522,6.716377040893931],[12.213264179285295,6.741953664394527],[12.461952410471072,6.767530287895093],[12.710640641656846,6.793106911395689],[12.959328872842622,6.818683534896255],[13.208017104028398,6.844260158396821],[13.456705335214176,6.869836781897389],[13.70539356639996,6.895413405397871],[13.954081797585747,6.920990028898325],[14.202770028771535,6.946566652398779],[14.45145825995732,6.972143275899262],[14.700146491143085,6.997719899399941],[14.94883472232885,7.023296522900621],[15.197522953514628,7.048873146401302],[15.446211184700395,7.074449769901983],[15.69489941588617,7.100026393402549],[15.943587647071944,7.125603016903145],[16.192275878257718,7.151179640403711],[16.44096410944349,7.1767562639043065],[16.68965234062927,7.202332887404874],[16.938340571815043,7.227909510905441],[17.18702880300082,7.253486134406008],[17.435717034186602,7.279062757906547],[17.684405265372366,7.304639381407226],[17.93309349655813,7.330216004907907],[18.181781727743893,7.355792628408587],[18.43046995892966,7.381369251909266],[18.679158190115444,7.406945875409749],[18.92784642130123,7.432522498910231],[19.176534652487014,7.458099122410713],[19.425222883672802,7.483675745911167],[19.67391111485858,7.509252369411733],[19.922599346044354,7.534828992912329],[20.171287577230128,7.560405616412895],[20.419975808415906,7.585982239913462],[20.66866403960168,7.61155886341403],[20.917352270787458,7.637135486914596],[21.16604050197323,7.662712110415192],[21.414728733159006,7.688288733915758],[21.663341950883467,7.714584256615439],[21.911953236188626,7.740898298853639],[22.1605645214938,7.767212341091814],[22.409175806798963,7.793526383330015],[22.657249811765443,7.824354810258457],[22.905092558282348,7.857126337518524],[23.152935304799247,7.889897864778618],[23.400778051316152,7.922669392038685],[23.648582209993354,7.955700949760368],[23.895261125497928,7.996315142421112],[24.141940041002517,8.036929335081858],[24.388618956507095,8.077543527742574],[24.635297872011684,8.11815772040332],[24.88145885056656,8.161634070021623]],"offsets":[-0.512,-0.003,0,0.088,0.506],"speed":3.2308318304175887,"steer":0.22210197150707245,"physics":[2.8711249218552553,1.2217303432379762,[[0,1],[20,0.8999999761581421],[60,0.800000011920929],[120,0.699999988079071]]]}''')


class Navigation:
    def __init__(self, length=80.):
        self.points = np.column_stack((np.zeros(81), -np.linspace(0., length, 81)))
        self.pos = np.array([.4, -10.])
        self.R = np.eye(2)
        self.step = 4

    def recovery_path(self, step):
        if step != self.step:
            raise RuntimeError('stale')
        return np.column_stack((np.full(10, -.4), np.linspace(.8, 8., 10)))


class ProgressiveLatticeTests(unittest.TestCase):
    def manager(self, speed=0., maximum=8.):
        manager = native.MultiLevelDecisionManager({'mode':'perception', 'max_speed':maximum})
        manager._current_ego_speed = speed
        manager._current_ego_actor = None
        return manager

    @staticmethod
    def actor(steer=0., maximum=35., road_kmh=50., curve=None):
        wheels=[NS(position=NS(x=x,y=y,z=z),max_steer_angle=maximum if x>0 else 0.)
                for x,y,z in ((140.,-80.,20.),(140.,80.,20.),
                              (-140.,-80.,-40.),(-140.,80.,-40.))]
        physics=NS(wheels=wheels,steering_curve=curve or [NS(x=0.,y=1.),NS(x=100.,y=.5)])
        return NS(id=4,get_speed_limit=lambda:road_kmh,get_physics_control=lambda:physics,
                  get_control=lambda:NS(steer=steer))

    def test_bound_public_route_is_extended_without_replacing_old_provider(self):
        nav = Navigation()
        agent = NS(_tr_recovery_route_path=nav.recovery_path)
        old = nav.recovery_path(4).copy()
        reference = extended_reference(agent, 4, distance=30.)
        self.assertGreater(reference[-1, 1], 29.)
        self.assertGreater(len(reference), 10)
        np.testing.assert_array_equal(nav.recovery_path(4), old)
        with self.assertRaises(RuntimeError):
            extended_reference(agent, 5)
        nav.pos = np.array([0., -78.])
        end = extended_reference(agent, 4, distance=30.)
        self.assertLessEqual(end[-1, 1], 2.+1e-8)
        self.assertLessEqual(np.max(end[:, 1]), 2.+1e-8)

    def test_high_speed_has_ten_knots_with_long_spatial_support(self):
        manager = self.manager(speed=6.)
        reference = np.column_stack((np.zeros(100), np.linspace(.25, 30., 100)))
        candidates = list(generate(manager, native, reference, [0.], 8., transitions=(12.,)))
        fast = max((c for _, c in candidates), key=lambda c:c.command_speed)
        self.assertEqual(fast.command_speed, 8.)
        self.assertEqual(fast.waypoints.shape, (10, 2))
        self.assertEqual(fast.horizon_s, 2.)
        self.assertGreater(fast.waypoints[-1, 1], 8.)
        self.assertGreater(len(fast.path.points), 10)
        self.assertEqual([p.shape for p in fast.execution_bounds], [(10, 2), (10, 2)])

    def test_frenet_matches_actual_offset_and_heading(self):
        angle = .12
        forward = np.array([np.sin(angle), np.cos(angle)])
        right = np.array([np.cos(angle), -np.sin(angle)])
        reference = np.linspace(.25, 30., 121)[:, None]*forward+.4*right
        geometry = frenet_geometry(reference, -1.4, 12.)
        np.testing.assert_allclose(geometry[0], [0., 0.], atol=1e-12)
        self.assertLess(abs(geometry[1, 0]/geometry[1, 1]), .002)
        np.testing.assert_allclose(geometry[-1], reference[-1]-1.4*right, atol=1e-6)

    def test_lateral_motion_respects_curvature_and_vehicle_steering(self):
        manager = self.manager()
        reference = np.column_stack((np.zeros(120), np.linspace(.25, 30., 120)))
        candidates = list(generate(manager, native, reference, [-3.5], 8., transitions=(16.,)))
        self.assertTrue(candidates)
        fast = max((c for _, c in candidates), key=lambda c:c.command_speed)
        self.assertLess(fast.command_speed, 8.)
        self.assertLessEqual(fast.kinematic_proof['maximum_lateral_acceleration_mps2'], 4.+1e-5)
        self.assertEqual(fast.kinematic_proof['lateral_comfort_reference_mps2'],2.)
        self.assertFalse(fast.kinematic_proof['lateral_comfort_reference_is_hard_constraint'])
        np.testing.assert_allclose(fast.path.points[-1], [-3.5, 30.], atol=1e-5)
        manager.progressive_max_curvature = .01
        self.assertFalse(list(generate(manager, native, reference, [-3.5], 8., transitions=(16.,))))

    def test_road_speed_limit_is_a_physical_ceiling_not_a_fixed_l2_cap(self):
        manager = self.manager(speed=4.)
        manager._current_ego_actor = self.actor(road_kmh=18.)
        reference = np.column_stack((np.zeros(100), np.linspace(.25, 30., 100)))
        candidates = list(generate(manager, native, reference, [0.], 8., transitions=(12.,)))
        self.assertTrue(candidates)
        self.assertEqual(max(c.command_speed for _, c in candidates), 5.)

    def test_own_vehicle_steering_veto_covers_the_full_geometry(self):
        manager = self.manager()
        manager._current_ego_actor=self.actor(maximum=5.)
        reference=np.column_stack((np.zeros(120),np.linspace(.25,30.,120)))
        self.assertFalse(list(generate(manager,native,reference,[-3.5],8.,transitions=(16.,))))

    def test_speed_dependent_steering_scale_is_checked_on_execution_bounds(self):
        manager=self.manager()
        manager._current_ego_actor=self.actor(curve=[NS(x=0.,y=1.),NS(x=25.,y=.1)])
        reference=np.column_stack((np.zeros(120),np.linspace(.25,30.,120)))
        candidates=list(generate(manager,native,reference,[-3.5],8.,transitions=(16.,)))
        self.assertTrue(candidates)
        self.assertTrue(all(c.kinematic_proof['steering_physics_available'] for _,c in candidates))
        self.assertTrue(all(c.kinematic_proof['maximum_steering_ratio']<=1.+1e-5 for _,c in candidates))

    def test_reference_endpoint_is_never_clipped_or_extrapolated_as_executable(self):
        manager = self.manager(speed=6.)
        short = np.column_stack((np.zeros(41), np.linspace(0., 8., 41)))
        self.assertIsNone(make_candidate(manager, native, short, 8.))
        long = np.column_stack((np.zeros(121), np.linspace(0., 24., 121)))
        moving = make_candidate(manager, native, long, 8.)
        stop = make_candidate(manager, native, long, 0., stop=True)
        self.assertIsNotNone(moving)
        self.assertIsNotNone(stop)
        self.assertEqual(stop.waypoints.shape, (10, 2))
        self.assertFalse(stop.moving)
        self.assertTrue(stop.kinematic_proof['stop_complete_within_horizon'])
        self.assertLessEqual(stop.kinematic_proof['maximum_stop_time_s'], 2.)
        with self.assertRaises(ValueError):
            make_candidate(manager, native, long, 5., horizon_steps=20)

    def test_low_speed_is_not_rejected_because_support_geometry_is_long(self):
        manager = self.manager()
        geometry = np.column_stack((np.zeros(121), np.linspace(0., 24., 121)))
        candidate = make_candidate(manager, native, geometry, .2)
        self.assertIsNotNone(candidate)
        self.assertTrue(candidate.moving)
        self.assertEqual(candidate.progress_reference, 'two_second_requested_travel')

    def test_coarse_sideways_first_chord_cannot_masquerade_as_a_feasible_turn(self):
        manager=self.manager(speed=1.)
        coarse=np.array([[-.4154,.4768],[-.7237,1.1621],[-1.1464,1.9594],
            [-1.5976,2.9090],[-2.0505,4.0236],[-2.5,6.],[-3.,9.],[-3.5,15.]])
        self.assertIsNone(make_candidate(manager,native,coarse,1.3))
        self.assertIsNone(make_candidate(manager,native,coarse,0.,stop=True))

    def test_dense_frenet_initial_tangent_is_recorded_for_execution_contract(self):
        manager=self.manager()
        reference=np.column_stack((np.full(121,-.4),np.linspace(.25,30.,121)))
        geometry=frenet_geometry(reference,-3.5,16.)
        candidate=make_candidate(manager,native,geometry,2.)
        self.assertIsNotNone(candidate)
        self.assertLess(candidate.kinematic_proof['initial_tangent_error_deg'],.01)

    def test_quintic_initial_curvature_matches_left_right_and_skew_route(self):
        h=.005
        for angle in (-.25,0.,.25):
            tangent=np.array([np.sin(angle),np.cos(angle)])
            normal=np.array([np.cos(angle),-np.sin(angle)])
            reference=np.linspace(.25,28.,120)[:,None]*tangent+.4*normal
            for desired in (-.12,.12):
                geometry=frenet_geometry(reference,-2.5,12.,spacing=h,initial_curvature=desired)
                p=geometry[:5]
                # Fourth-order forward velocity and third-order acceleration
                # at s=0, instead of a coarse first-chord heading estimate.
                v=(-25*p[0]+48*p[1]-36*p[2]+16*p[3]-3*p[4])/(12*h)
                a=(35*p[0]-104*p[1]+114*p[2]-56*p[3]+11*p[4])/(12*h*h)
                actual=(v[1]*a[0]-v[0]*a[1])/np.linalg.norm(v)**3
                self.assertAlmostEqual(actual,desired,delta=1e-6)
                self.assertAlmostEqual(v[0],0.,delta=1e-8)
                self.assertGreater(v[1],0.)
                np.testing.assert_allclose(geometry[-1],reference[-1]-2.5*normal,atol=1e-6)

    def test_generate_uses_actual_steer_and_3d_axle_mapping_with_kmh_curve(self):
        reference=np.column_stack((np.zeros(120),np.linspace(.25,28.,120)))
        for steer in (-.08,.08):
            manager=self.manager(speed=2.)
            manager._current_ego_actor=self.actor(steer=steer,maximum=70.,
                curve=[NS(x=0.,y=1.),NS(x=20.,y=.8)])
            candidates=list(generate(manager,native,reference,[-2.5],8.,transitions=(12.,)))
            self.assertTrue(candidates)
            wheelbase=math.hypot(2.8,.6)
            expected=math.tan(steer*math.radians(70.)*(1.-.2*7.2/20.))/wheelbase
            for _,candidate in candidates:
                proof=candidate.kinematic_proof
                self.assertAlmostEqual(proof['initial_curvature_inv_m'],expected,places=12)
                self.assertEqual(proof['initial_curvature_source'],
                    'actor.get_control().steer_NAV_PP_3d_axle_mapping')
                points=candidate.path.points
                # make_candidate removes the zero-origin row. Curvature has
                # the same initial turn sign even after float32 path storage.
                self.assertEqual(np.sign(points[1,0]-2.*points[0,0]),np.sign(steer))

    def test_missing_executed_steer_cannot_silently_reset_live_curvature(self):
        manager=self.manager();manager._current_ego_actor=self.actor()
        del manager._current_ego_actor.get_control
        reference=np.column_stack((np.zeros(120),np.linspace(.25,28.,120)))
        with self.assertRaisesRegex(ValueError,'executed steer unavailable'):
            list(generate(manager,native,reference,[0.],8.))

    def test_nonfinite_actual_state_cannot_be_normalized_to_zero_curvature(self):
        reference=np.column_stack((np.zeros(120),np.linspace(.25,28.,120)))
        for steer,speed in ((float('nan'),1.),(1.1,1.),(.1,float('nan'))):
            manager=self.manager(speed=speed);manager._current_ego_actor=self.actor(steer=steer)
            with self.assertRaisesRegex(ValueError,'steer or speed invalid'):
                list(generate(manager,native,reference,[0.],8.))

    def test_execution_physics_snapshot_takes_priority_over_later_actor_snapshot(self):
        manager=self.manager(speed=2.)
        actor=self.actor(steer=.08,maximum=70.)
        def forbidden_snapshot():
            raise AssertionError('must reuse actual execution physics, not reread suspension')
        actor.get_physics_control=forbidden_snapshot
        manager._current_ego_actor=actor
        manager._progressive_execution_physics=(2.8711285865082634,math.radians(70.),[(0.,1.),(20.,.9)])
        reference=np.column_stack((np.zeros(120),np.linspace(.25,28.,120)))
        candidates=list(generate(manager,native,reference,[-2.5],8.,transitions=(12.,)))
        self.assertTrue(candidates)
        expected=math.tan(.08*math.radians(70.)*(1.-.1*7.2/20.))/2.8711285865082634
        for _,candidate in candidates:
            self.assertEqual(candidate.kinematic_proof['initial_curvature_inv_m'],expected)
        self.assertEqual(_own_limits(manager)[1][0],2.8711285865082634)

    def test_present_invalid_execution_cache_cannot_fall_back_or_reuse_prior_valid_cache(self):
        manager=self.manager();manager._current_ego_actor=self.actor()
        manager._current_timestamp=1.
        manager._progressive_execution_physics=(2.87,math.radians(70.),[(0.,1.)])
        self.assertIsNotNone(_own_limits(manager)[1])
        for invalid in (None,(float('nan'),1.,[]),(2.87,1.,[(0.,0.)]),(2.87,1.,[(0.,1.),(0.,.9)])):
            manager._progressive_execution_physics=invalid
            with self.assertRaisesRegex(ValueError,'Invalid cached execution physics'):
                _own_limits(manager)

    def test_slow_bound_includes_immediate_braking_even_after_acceleration_request(self):
        manager=self.manager(speed=.45)
        geometry=np.column_stack((np.zeros(141),np.linspace(0.,28.,141)))
        candidate=make_candidate(manager,native,geometry,2.)
        self.assertIsNotNone(candidate)
        slow=candidate.execution_bounds[0]
        # Residual strong brake can stop before .2 s even with a new throttle
        # request. Old bound incorrectly required .09 m of coasting first.
        self.assertAlmostEqual(slow[0,1],.45**2/(2.*13.),places=7)
        self.assertLess(slow[0,1],.01)
        np.testing.assert_allclose(slow[:,1],slow[0,1],atol=1e-7)
        self.assertEqual(candidate.horizon_s,2.)
        self.assertEqual(candidate.kinematic_proof['slow_response_latency_s'],0.)
        self.assertEqual(candidate.kinematic_proof['fast_target_speed_mps'],3.6)

    def test_speed_grid_adds_geometry_specific_fast_overshoot_boundary(self):
        manager=self.manager(speed=1.8)
        # The historical 2 m/s2 setting remains an explicit supported choice.
        manager.progressive_max_lateral_acceleration=2.
        reference=np.column_stack((np.zeros(120),np.linspace(.25,28.,120)))
        candidates=list(generate(manager,native,reference,[-2.709],8.,transitions=(12.,)))
        self.assertTrue(candidates)
        speeds=[c.command_speed for _,c in candidates]
        between=[c for _,c in candidates if 2.<c.command_speed<4.]
        self.assertTrue(between,speeds)
        boundary=max(between,key=lambda c:c.command_speed)
        proof=boundary.kinematic_proof
        self.assertAlmostEqual(proof['fast_target_speed_mps'],boundary.command_speed+1.6)
        self.assertLessEqual(proof['maximum_lateral_acceleration_mps2'],2.+1e-5)
        self.assertEqual(boundary.waypoints.shape,(10,2))
        for bound in boundary.execution_bounds:self.assertEqual(bound.shape,(10,2))

    def test_real_turning_state_is_not_forced_to_stop_by_comfort_only_limit(self):
        manager=self.manager(speed=RTV336['speed'])
        manager._current_ego_actor=NS(id=1,get_speed_limit=lambda:28.8,
            get_control=lambda:NS(steer=RTV336['steer']))
        manager._progressive_execution_physics=RTV336['physics']
        manager.progressive_max_lateral_acceleration=2.
        self.assertEqual(list(generate(manager,native,RTV336['reference'],RTV336['offsets'],8.)),[])
        del manager.progressive_max_lateral_acceleration
        candidates=list(generate(manager,native,RTV336['reference'],RTV336['offsets'],8.))
        self.assertEqual(len(candidates),42)
        self.assertFalse(hasattr(manager,'progressive_max_lateral_acceleration'))
        for _,candidate in candidates:
            proof=candidate.kinematic_proof
            self.assertEqual(proof['lateral_limit_mps2'],L2_MOVING_LATERAL_LIMIT_MPS2)
            self.assertEqual(proof['lateral_comfort_reference_mps2'],LATERAL_COMFORT_REFERENCE_MPS2)
            self.assertEqual(proof['lateral_limit_source'],'explicit_generated_l2_motion_engineering_setting')
            self.assertLessEqual(proof['maximum_lateral_acceleration_mps2'],4.+1e-5)
            self.assertLessEqual(proof['maximum_steering_ratio'],1.+1e-5)
            self.assertIn('not_identified_friction',proof['lateral_setting_scope'])
            self.assertEqual(candidate.waypoints.shape,(10,2))
            self.assertTrue(all(p.shape==(10,2) for p in candidate.execution_bounds))
        selected=next(c for _,c in candidates if c.command_speed==.3)
        # The target requests a slowdown; it does not replace the measured
        # initial speed. During nominal response latency the first .2 s still
        # covers approximately initial_speed*.2, before deceleration ramps.
        self.assertAlmostEqual(np.linalg.norm(selected.waypoints[0]),RTV336['speed']*.2,delta=.002)
        self.assertGreater(np.linalg.norm(selected.waypoints[0]),.6)

    def test_generated_moving_override_does_not_silently_relax_direct_or_stop_callers(self):
        manager=self.manager(speed=RTV336['speed'])
        manager._current_ego_actor=NS(id=1,get_speed_limit=lambda:28.8,
            get_control=lambda:NS(steer=RTV336['steer']))
        manager._progressive_execution_physics=RTV336['physics']
        generated=list(generate(manager,native,RTV336['reference'],RTV336['offsets'],8.))
        moving=next(c for _,c in generated if c.command_speed==.3)
        self.assertIsNone(make_candidate(manager,native,moving.path.points,.3))
        explicit=make_candidate(manager,native,moving.path.points,.3,moving_lateral_limit=4.)
        self.assertIsNotNone(explicit)
        straight=np.column_stack((np.zeros(141),np.linspace(0.,28.,141)))
        # These direct-call paths are shared by legacy NAV/stop diagnostics;
        # neither inherits a manager mutation from generate().
        direct=make_candidate(manager,native,straight,.3)
        stop=make_candidate(manager,native,straight,0.,stop=True)
        for candidate in (direct,stop):
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate.kinematic_proof['lateral_limit_mps2'],2.)
            self.assertEqual(candidate.kinematic_proof['lateral_limit_source'],'legacy_direct_execution_guard')
        with self.assertRaisesRegex(ValueError,'cannot change native stop'):
            make_candidate(manager,native,straight,0.,stop=True,moving_lateral_limit=4.)


if __name__ == '__main__':
    unittest.main()
