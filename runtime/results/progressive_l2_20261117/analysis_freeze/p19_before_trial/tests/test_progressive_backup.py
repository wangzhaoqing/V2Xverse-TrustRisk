"""Backup diagnostics bind the native action, not an attractive alternate path."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from l2_field import test_risk_planner as fixtures
from variants.progressive_l2.l2_field import backup
from variants.progressive_l2.l2_field.contact import continuous_contact
from variants.progressive_l2.l2_field.field import OccupancyField


class ProgressiveBackupTests(unittest.TestCase):
    def manager(self):
        manager=fixtures.RiskPlannerTests().manager()
        manager._current_ego_speed=.8
        manager._nominal_curvature=.04
        manager._nominal_steer=.13
        return manager

    def test_native_geometry_bounds_and_actual_steer_are_bound(self):
        manager=self.manager()
        expected=manager._emergency_stop_candidate(np.zeros((10,2)),manager._physical_predictions,None)
        observed=[]
        native=manager._emergency_stop_candidate
        def record(raw,predictions,actor):
            observed.append((raw.copy(),predictions,actor))
            return native(raw,predictions,actor)
        manager._emergency_stop_candidate=record
        actor=object()
        candidate=backup.native_braking_rollout(manager,fixtures.native,actor)
        self.assertEqual(observed[0][0].shape,(10,2))
        self.assertIs(observed[0][1],manager._physical_predictions)
        self.assertIs(observed[0][2],actor)
        np.testing.assert_array_equal(candidate.path.points,expected.path.points)
        np.testing.assert_array_equal(candidate.waypoints,expected.waypoints)
        for left,right in zip(candidate.execution_bounds,expected.execution_bounds):
            np.testing.assert_array_equal(left,right)
        self.assertEqual(candidate.backup_control,dict(steer=.13,brake=1.,throttle=0.))
        self.assertTrue(candidate.kinematic_proof['ok'],candidate.kinematic_proof)
        self.assertTrue(candidate.kinematic_proof['diagnostic_only'])
        self.assertTrue(candidate.backup_advisory)
        json.dumps(candidate.kinematic_proof,allow_nan=False)

    def test_selected_lateral_geometry_does_not_change_native_backup(self):
        manager=self.manager()
        manager._progressive_selected_geometry=np.column_stack((np.zeros(10),np.arange(10.)))
        straight=backup.native_braking_rollout(manager,fixtures.native,None)
        manager._progressive_selected_geometry=np.column_stack((np.full(10,-3.5),np.arange(10.)))
        lateral=backup.native_braking_rollout(manager,fixtures.native,None)
        np.testing.assert_array_equal(straight.path.points,lateral.path.points)
        np.testing.assert_array_equal(straight.waypoints,lateral.waypoints)
        self.assertEqual(straight.backup_control,lateral.backup_control)

    def test_unprovable_dynamics_remains_a_failed_advisory(self):
        manager=self.manager()
        manager.progressive_max_lateral_acceleration=1e-8
        candidate=backup.native_braking_rollout(manager,fixtures.native,None)
        self.assertFalse(candidate.kinematic_proof['ok'])
        self.assertEqual(candidate.kinematic_proof['reason'],'native_braking_dynamics_unproven')
        self.assertEqual(candidate.backup_control['steer'],manager._nominal_steer)
        self.assertEqual(candidate.profile.name,'emergency_stop')

    def test_reconstruction_mismatch_cannot_inherit_success(self):
        manager=self.manager()
        original=backup.make_candidate
        def wrong(*args,**kwargs):
            result=original(*args,**kwargs)
            result.execution_bounds[1]=result.execution_bounds[1].copy()
            result.execution_bounds[1][2,0]+=.1
            return result
        with patch.object(backup,'make_candidate',side_effect=wrong):
            candidate=backup.native_braking_rollout(manager,fixtures.native,None)
        self.assertFalse(candidate.kinematic_proof['ok'])
        self.assertEqual(candidate.kinematic_proof['reason'],'native_braking_rollout_mismatch')

    def test_invalid_actual_steer_is_not_certified_or_written_as_nan(self):
        manager=self.manager();manager._nominal_steer=float('nan')
        candidate=backup.native_braking_rollout(manager,fixtures.native,None)
        self.assertFalse(candidate.kinematic_proof['ok'])
        self.assertIsNone(candidate.backup_control['steer'])
        json.dumps(candidate.backup_control,allow_nan=False)
        json.dumps(candidate.kinematic_proof,allow_nan=False)

    def actor(self,steer=-.022):
        def wheel(x,y,z):
            return NS(position=NS(x=x,y=y,z=z),max_steer_angle=60.)
        physics=NS(wheels=[wheel(140.,75.,0.),wheel(140.,-75.,0.),
                           wheel(-140.,75.,10.),wheel(-140.,-75.,10.)],
                   steering_curve=[NS(x=0.,y=1.),NS(x=20.,y=.9),NS(x=60.,y=.8)])
        return NS(id=77,get_control=lambda:NS(steer=steer),get_physics_control=lambda:physics)

    def test_executed_hold_uses_nav_mapper_units_and_axle_means(self):
        manager=self.manager();manager._current_ego_speed=4.
        manager._nominal_steer=.802;manager._nominal_curvature=.445
        actor=self.actor()
        result=backup.executed_braking_rollout(manager,fixtures.native,actor)
        wheelbase=math.sqrt(280.**2+10.**2)*.01
        scale=1.-.1*(4.*3.6/20.)
        curvature=math.tan(-.022*math.radians(60.)*scale)/wheelbase
        self.assertAlmostEqual(result.backup_curvature,curvature,places=12)
        self.assertAlmostEqual(result.kinematic_proof['steering_mapping']['wheelbase_m'],wheelbase,places=12)
        self.assertEqual(result.kinematic_proof['steering_mapping']['curve_query_kmh'],14.4)
        self.assertEqual(result.backup_control,dict(steer=-.022,brake=1.,throttle=0.))
        self.assertEqual(result.kinematic_proof['source'],'executed_steer_hold_v1')
        self.assertEqual(result.kinematic_proof['prior_applied_steer'],-.022)
        self.assertTrue(np.all(result.path.points[:,0]<0.))
        self.assertEqual(manager._nominal_steer,.802)
        self.assertEqual(manager._nominal_curvature,.445)
        json.dumps(result.kinematic_proof,allow_nan=False)

    def test_real_execution_install_cache_wins_over_new_wheel_snapshot(self):
        manager=self.manager();actor=self.actor()
        # The P6 failure differed by only 3.55e-8 m between install and first
        # L2 snapshots. Preserve the real execution value exactly, not a
        # tolerance adjustment or a rounded third value.
        installed=(2.8711285865082634,1.2217303432379762,
                   [(0.,1.),(20.,.8999999761581421)])
        manager._progressive_execution_physics=installed
        manager._executed_braking_physics=((actor.id,id(actor)),
            (2.871128551052783,installed[1],installed[2]))
        def unexpected_read():raise RuntimeError('must use the installed execution snapshot')
        actor.get_physics_control=unexpected_read
        result=backup.executed_braking_rollout(manager,fixtures.native,actor)
        mapping=result.kinematic_proof['steering_mapping']
        self.assertEqual(mapping['wheelbase_m'],installed[0])
        self.assertEqual(mapping['maximum_steer_angle_rad'],installed[1])
        self.assertEqual(mapping['steering_curve_kmh'],[list(p) for p in installed[2]])
        self.assertEqual(mapping['physics_source'],'controller._ego_steering_physics_install_cache')
        scale=float(np.interp(.8*3.6,[p[0] for p in installed[2]],[p[1] for p in installed[2]]))
        self.assertAlmostEqual(result.backup_curvature,math.tan(-.022*installed[1]*scale)/installed[0],places=14)

    def test_invalid_installed_execution_cache_does_not_fall_back_to_actor(self):
        for installed in (None,(.5,.8,[]),(2.8,float('nan'),[]),(2.8,.8,[(0.,-1.)]),
                          (2.8,.8,[(0.,1.),(0.,.9)]),{'wheelbase_m':2.8}):
            manager=self.manager();manager._progressive_execution_physics=installed
            with self.assertRaises(ValueError):
                backup.executed_braking_rollout(manager,fixtures.native,self.actor())
            self.assertEqual(manager._nominal_steer,.13)
            self.assertEqual(manager._nominal_curvature,.04)

    def test_executed_hold_retains_native_geometry_nominal_and_fast_only(self):
        manager=self.manager();actor=self.actor()
        actual=backup.executed_braking_rollout(manager,fixtures.native,actor)
        original=(manager._nominal_steer,manager._nominal_curvature)
        try:
            manager._nominal_steer=actual.prior_applied_steer
            manager._nominal_curvature=actual.backup_curvature
            expected=backup.native_braking_rollout(manager,fixtures.native,actor)
        finally:manager._nominal_steer,manager._nominal_curvature=original
        np.testing.assert_array_equal(actual.path.points,expected.path.points)
        np.testing.assert_array_equal(actual.waypoints,expected.waypoints)
        np.testing.assert_array_equal(actual.execution_bounds[1],expected.execution_bounds[1])
        self.assertGreater(float(np.max(np.abs(actual.execution_bounds[0]-expected.execution_bounds[0]))),.1)
        override=actual.kinematic_proof['slow_execution_override']
        np.testing.assert_array_equal(override['native_slow_xy'],expected.execution_bounds[0])
        self.assertTrue(override['ok'])
        self.assertEqual(actual.kinematic_proof['native_match_diagnostic_scope'],
                         'before_explicit_immediate_slow_override')

    def test_immediate_slow_brakes_at_zero_latency_until_rest(self):
        manager=self.manager();manager._current_ego_speed=4.
        result=backup.executed_braking_rollout(manager,fixtures.native,self.actor(0.))
        override=result.kinematic_proof['slow_execution_override']
        self.assertEqual(override['deceleration_mps2'],13.)
        self.assertEqual(override['latency_s'],0.)
        self.assertEqual(override['target_speed_mps'],0.)
        self.assertAlmostEqual(override['stop_time_s'],4./13.)
        self.assertEqual(override['native_parameters'],dict(
            emergency_deceleration_mps2=manager.emergency_deceleration,
            response_latency_s=manager.response_latency,planner_dt=manager.planner_dt))
        # The first 0.2 s must already include strong braking, not 0.8 m coasting.
        expected=np.array([.54]+[16./26.]*9)
        np.testing.assert_allclose(result.execution_bounds[0][:,0],0.,atol=1e-12)
        np.testing.assert_allclose(result.execution_bounds[0][:,1],expected,rtol=0.,atol=1e-12)
        np.testing.assert_allclose(override['progress_m'],expected,rtol=0.,atol=1e-12)
        self.assertGreater(override['native_slow_xy'][0][1],.79)
        self.assertAlmostEqual(override['native_slow_xy'][-1][1],.8+16./26.)
        json.dumps(result.kinematic_proof,allow_nan=False)

    def test_immediate_slow_change_never_recomputes_or_rewrites_native_metrics(self):
        manager=self.manager();manager._current_ego_speed=4.
        native=manager._emergency_stop_candidate;observed={}
        def record(*args):
            result=native(*args)
            result.metrics.native_counterexample='unchanged'
            observed.update(metrics=result.metrics,geometry=result.path.points.copy(),
                nominal=result.waypoints.copy(),fast=result.execution_bounds[1].copy())
            return result
        manager._emergency_stop_candidate=record
        result=backup.executed_braking_rollout(manager,fixtures.native,self.actor())
        self.assertIs(result.metrics,observed['metrics'])
        self.assertEqual(result.metrics.native_counterexample,'unchanged')
        np.testing.assert_array_equal(result.path.points,observed['geometry'])
        np.testing.assert_array_equal(result.waypoints,observed['nominal'])
        np.testing.assert_array_equal(result.execution_bounds[1],observed['fast'])
        self.assertTrue(result.kinematic_proof['slow_execution_override']['native_metrics_unchanged'])
        self.assertFalse(result.kinematic_proof['slow_execution_override']['native_metrics_recomputed'])

    def test_immediate_slow_contact_cannot_hide_behind_old_coasting_boundary(self):
        manager=self.manager();manager._current_ego_speed=4.
        result=backup.executed_braking_rollout(manager,fixtures.native,self.actor(0.))
        prior=NS(path=NS(points=result.path.points),waypoints=result.waypoints,
            execution_bounds=[np.array(result.kinematic_proof['slow_execution_override']['native_slow_xy']),
                              result.execution_bounds[1]])
        # A crossing object reaches the shorter braking position at t=0.2 s.
        # All native coasting branches have already passed it at that instant.
        field=OccupancyField([dict(source='fused',id=1,extent=[.04,.04],yaw=0.,
            confidence=.9,sigma=[.1]*11,xy=[[10.,.54],[0.,.54]]+[[10.,.54]]*9)],.2)
        old=continuous_contact(field,prior,.2,[.04,.04])
        current=continuous_contact(field,result,.2,[.04,.04])
        self.assertTrue(old['ok'],old)
        self.assertFalse(current['ok'],current)
        self.assertEqual(current['reason'],'predicted_footprint_contact')
        self.assertEqual(current['hypotheses'][0]['contact'],dict(time_s=.2,execution='slow'))

    def test_failed_immediate_geometry_keeps_real_held_steer_and_failed_proof(self):
        manager=self.manager();manager._current_ego_speed=4.
        native=manager._emergency_stop_candidate
        def unsupported(*args):
            candidate=native(*args)
            candidate.path.points=np.column_stack((np.zeros(10),np.linspace(.001,.01,10)))
            return candidate
        manager._emergency_stop_candidate=unsupported
        result=backup.executed_braking_rollout(manager,fixtures.native,self.actor(-.12))
        self.assertFalse(result.kinematic_proof['ok'])
        self.assertFalse(result.kinematic_proof['slow_execution_override']['ok'])
        self.assertEqual(result.kinematic_proof['reason'],'immediate_braking_slow_bound_unproven')
        self.assertEqual(result.backup_control,dict(steer=-.12,brake=1.,throttle=0.))
        self.assertEqual(manager._nominal_steer,.13)
        self.assertEqual(manager._nominal_curvature,.04)

    def test_executed_hold_restores_nominal_state_even_if_native_generation_raises(self):
        manager=self.manager()
        old=(manager._nominal_steer,manager._nominal_curvature)
        def fail(*args):raise RuntimeError('native failed')
        manager._emergency_stop_candidate=fail
        with self.assertRaises(RuntimeError):
            backup.executed_braking_rollout(manager,fixtures.native,self.actor())
        self.assertEqual((manager._nominal_steer,manager._nominal_curvature),old)

    def test_executed_hold_does_not_guess_unknown_steer_or_physics(self):
        manager=self.manager()
        invalid=[None,self.actor(float('nan')),NS(get_control=lambda:NS(steer=.1))]
        for actor in invalid:
            with self.assertRaises(ValueError):
                backup.executed_braking_rollout(manager,fixtures.native,actor)
        self.assertEqual(manager._nominal_steer,.13)
        self.assertEqual(manager._nominal_curvature,.04)

    def test_executed_hold_preserves_failed_dynamics_diagnostic(self):
        manager=self.manager();manager.progressive_max_lateral_acceleration=1e-10
        result=backup.executed_braking_rollout(manager,fixtures.native,self.actor())
        self.assertFalse(result.kinematic_proof['ok'])
        self.assertEqual(result.kinematic_proof['source'],'executed_steer_hold_v1')
        self.assertEqual(result.backup_control['steer'],-.022)

    def test_real_negative_stopped_speed_jitter_matches_native_preview_clamp(self):
        manager=self.manager()
        raw_speed=-.00018349821973053572
        manager._current_ego_speed=raw_speed
        result=backup.executed_braking_rollout(manager,fixtures.native,self.actor())
        mapping=result.kinematic_proof['steering_mapping']
        self.assertEqual(mapping['raw_ego_speed_mps'],raw_speed)
        self.assertEqual(mapping['ego_speed_mps'],0.)
        self.assertEqual(mapping['curve_query_kmh'],0.)
        self.assertEqual(mapping['steering_scale'],1.)
        expected=math.tan(-.022*math.radians(60.))/(math.sqrt(280.**2+10.**2)*.01)
        self.assertAlmostEqual(result.backup_curvature,expected,places=12)
        self.assertEqual(manager._current_ego_speed,raw_speed)
        self.assertEqual(manager._nominal_steer,.13)
        self.assertEqual(manager._nominal_curvature,.04)
        self.assertTrue(result.kinematic_proof['ok'],result.kinematic_proof)
        json.dumps(result.kinematic_proof,allow_nan=False)

    def test_nonfinite_speed_is_not_clamped_into_a_valid_map_input(self):
        for speed in (float('nan'),float('inf'),-float('inf')):
            manager=self.manager();manager._current_ego_speed=speed
            with self.assertRaises(ValueError):
                backup.executed_braking_rollout(manager,fixtures.native,self.actor())
            self.assertEqual(manager._nominal_steer,.13)
            self.assertEqual(manager._nominal_curvature,.04)


if __name__=='__main__':unittest.main()
