"""Specific regressions for risk-ranked profiles and committed lane geometry."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'simulation/leaderboard'))
from team_code.trustrisk import multilevel_decision as native
from .field import OccupancyField
from .risk_planner import search, trajectories, RiskSession, frenet_path


class RiskPlannerTests(unittest.TestCase):
    def test_frenet_curve_matches_ego_offset_and_initial_heading(self):
        angle=.12
        forward=np.array([np.sin(angle),np.cos(angle)])
        right=np.array([np.cos(angle),-np.sin(angle)])
        stations=np.r_[.01,.02,np.linspace(.8,8.,10)]
        route=stations[:,None]*forward+.4*right
        shape=frenet_path(route,-.45,3.)
        # The actual ego is at the origin, facing local +y, off the route center.
        self.assertLess(abs(shape[0,0]),1e-4)
        self.assertLess(abs(shape[1,0]),1e-4)
        np.testing.assert_allclose(shape[-1],route[-1]-.45*right,atol=1e-6)

    def manager(self):
        manager = native.MultiLevelDecisionManager({'mode':'perception','max_speed':8.})
        manager._current_ego_speed = .7
        manager._current_ego_actor = None
        manager._physical_predictions = []
        manager._ego_extent = lambda:(.5,.4)
        manager._evaluate_candidate = lambda c,*args:self.evaluate(c)
        manager._candidate_cost = lambda c:0.
        return manager

    @staticmethod
    def evaluate(candidate):
        candidate.metrics = NS(admissible_safe=True,preferred_safe=True)
        candidate.road_check = {'ok':True}
        return candidate

    def test_actual_faster_low_risk_choice_and_final_road_veto(self):
        m=self.manager()
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route)
        path.nominal_speed=.8
        selected=m._combine_path_profile(path,native.MotionProfile('slow','cruise',1.))
        self.evaluate(selected)
        with patch.object(native,'validate_road',return_value={'ok':True}):
            chosen,_,_,rows=search(OccupancyField([],.2),m,native,route,selected,0.,.8)
            self.assertIsNotNone(chosen)
            self.assertGreater(chosen.command_speed,selected.command_speed)
            self.assertTrue(chosen.name.startswith('field_'))
            self.assertEqual(sum(r['gate']=='accepted' for r in rows),1)
        with patch.object(native,'validate_road',return_value={'ok':False}):
            self.assertIsNone(search(OccupancyField([],.2),m,native,route,selected,0.,.8)[0])

    def test_obstacle_forecast_changes_the_selected_motion(self):
        m=self.manager()
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route)
        path.nominal_speed=.8
        selected=m._combine_path_profile(path,native.MotionProfile('slow','cruise',1.))
        self.evaluate(selected)
        obstacle=dict(xy=[[0.,4.]]*11,sigma=[.15]*11,extent=[.5,.5],yaw=0.,confidence=1.)
        with patch.object(native,'validate_road',return_value={'ok':True}):
            empty=search(OccupancyField([],.2),m,native,route,selected,0.,.8)[0]
            blocked=search(OccupancyField([obstacle],.2),m,native,route,selected,0.,.8)[0]
        self.assertIsNotNone(empty)
        self.assertTrue(blocked is None or blocked.command_speed<empty.command_speed
                        or not np.allclose(blocked.path.points,empty.path.points))

    def test_identical_peak_heatmaps_have_different_timed_risk(self):
        def forecast(y):
            return dict(xy=np.column_stack((np.zeros(11),y)).tolist(),sigma=[.1]*11,
                        extent=[.2,.2],yaw=0.,confidence=1.)
        leaving=OccupancyField([forecast(np.linspace(4.,8.,11))],.2)
        approaching=OccupancyField([forecast(np.linspace(8.,4.,11))],.2)
        path=np.column_stack((np.zeros(10),np.linspace(.6,6.,10)))
        candidate=NS(waypoints=path,execution_bounds=[path,path])
        times=np.arange(11)*.2
        # Peak-over-time displays contain the same occupancies, in reverse time.
        probes=np.linspace(0.,10.,101)
        one=np.maximum.reduce([leaving.query(0.,probes,t) for t in times])
        two=np.maximum.reduce([approaching.query(0.,probes,t) for t in times])
        np.testing.assert_allclose(one,two,atol=1e-6)
        self.assertLess(leaving.score(candidate,.2,(.5,.4))[1],.01)
        self.assertEqual(approaching.score(candidate,.2,(.5,.4))[1],1.)

    def test_source_loss_retains_checked_stop_on_positive_contact(self):
        m=self.manager()
        m._current_ego_actor=NS(is_at_traffic_light=lambda:False)
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route)
        path.nominal_speed=1.
        selected=m._combine_path_profile(path,native.MotionProfile('native','cruise',1.))
        stop=m._combine_path_profile(path,native.MotionProfile('stop','stop',.2))
        self.evaluate(selected);self.evaluate(stop)
        m._controlled_stop_candidate=lambda *a:stop
        ref=RiskSession.__new__(RiskSession)
        ref.manager=m;ref.module=native;ref.last_shift=0.;ref.last_speed=0.
        ref.streams=NS(dual_fresh=False);ref.batch=(4,1)
        def build(*args):
            ref.frame=dict(field_built=True,gate='native_maneuver',tracks=[],native_score={'peak':1.})
        with patch('l2_field.online.Session.plan',side_effect=build), \
             patch('l2_field.risk_planner.OccupancyField',return_value=NS(score=lambda *a:(0.,0.))), \
             patch.object(native,'validate_road',return_value={'ok':True}):
            chosen,mode,_=ref.plan('recommended_trajectory','native',selected,selected)
            self.assertIs(chosen,stop)
            self.assertEqual(mode,'controlled_stop')
            self.assertEqual(ref.frame['gate'],'field_stop')

    def test_active_continuation_does_not_revert_to_stalled_nominal_or_override_hold(self):
        m=self.manager();m._current_ego_actor=NS(is_at_traffic_light=lambda:False)
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route);path.nominal_speed=.1
        selected=m._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        path=native.PathCandidate('field_keep',route);path.nominal_speed=.35
        pool=m._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        self.evaluate(selected);self.evaluate(pool)
        ref=RiskSession.__new__(RiskSession);ref.manager=m;ref.module=native
        ref.active=True;ref.pool_step=8;ref.agent=NS(step=8);ref.pool_count=3;ref.pool_candidate=pool
        ref.pool_records=[dict(gate='accepted',shift=0.)]
        ref.streams=NS(dual_fresh=True);ref.batch=(8,2);ref.last_shift=0.;ref.last_speed=0.
        def build(*args):
            ref.frame=dict(field_built=True,gate='native_maneuver',tracks=[],native_score={'peak':0.})
        with patch('l2_field.online.Session.plan',side_effect=build):
            chosen,_,_=ref.plan('recommended_trajectory','ordinary',selected,selected)
            self.assertIs(chosen,pool)
            self.assertIsNone(ref.plan('reserve_stop','semantic_hold',selected,selected))
            self.assertEqual(ref.frame['gate'],'protected_hold')

    def test_moving_confirmation_and_vru_reserve_cannot_be_accelerated(self):
        m=self.manager();m._current_ego_actor=NS(is_at_traffic_light=lambda:False)
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route);path.nominal_speed=1.5
        selected=m._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        self.evaluate(selected)
        ref=RiskSession.__new__(RiskSession);ref.manager=m;ref.module=native
        ref.active=False;ref.pool_candidate=None
        ref.streams=NS(dual_fresh=True);ref.batch=(8,2);ref.last_shift=0.;ref.last_speed=0.
        def build(*args):
            ref.frame=dict(field_built=True,gate='native_maneuver',tracks=[],native_score={'peak':0.})
        with patch('l2_field.online.Session.plan',side_effect=build), \
             patch('l2_field.risk_planner.search') as rank:
            for mode,reason in [('recommended_trajectory','persistent_blocker_l2_keep_until_bypass:blocker_shadow_lane_confirmation'),
                                ('recommended_trajectory','ghost_vru_continuity_l2:side_vru_l2_emergency_reserve'),
                                ('recommended_trajectory','l3_safe_moving_trajectory_confirmed:l3_side_vru_reserve_shadow:ok'),
                                ('follow','fresh_safe_gap_follow_replaces_obsolete_stop')]:
                self.assertIsNone(ref.plan(mode,reason,selected,selected))
                self.assertEqual(ref.frame['gate'],'protected_protocol')
            rank.assert_not_called()

    def test_owned_transition_never_changes_target_or_speeds_up(self):
        m=self.manager()
        path=native.PathCandidate('left',np.column_stack((np.linspace(0.,-3.5,10),np.linspace(1.,12.,10))),
                                  lane_change=True,target_lane_id=-2,target_lane_key=(34,0,-2))
        path.nominal_speed=1.2
        selected=m._combine_path_profile(path,native.MotionProfile('native','cruise',1.))
        pool=list(trajectories(m,native,selected,np.ones((10,2)),True))
        self.assertTrue(pool)
        for shift,c in pool:
            self.assertEqual(shift,0.)
            self.assertEqual(c.path.target_lane_key,path.target_lane_key)
            np.testing.assert_array_equal(c.path.points,path.points)
            self.assertLessEqual(c.command_speed,selected.command_speed+1e-6)

    def test_return_can_retime_after_clearance_without_changing_geometry_or_native_veto(self):
        m=self.manager();m._lane_change_returning_to_source=True
        shape=np.column_stack((np.linspace(0.,1.,10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('right',shape,lane_change=True,side='right',
                                  target_lane_id=-3,target_lane_key=(34,0,-3))
        path.nominal_speed=.8
        selected=m._combine_path_profile(path,native.MotionProfile('native','cruise',1.))
        self.evaluate(selected)
        with patch.object(native,'validate_road',return_value={'ok':True}):
            chosen,_,_,_=search(OccupancyField([],.2),m,native,shape,selected,0.,.8)
            self.assertIsNotNone(chosen)
            self.assertGreater(chosen.command_speed,selected.command_speed)
            self.assertLessEqual(chosen.command_speed,1.2)
            self.assertEqual(chosen.path.target_lane_key,path.target_lane_key)
            np.testing.assert_array_equal(chosen.path.points,path.points)
            def blocked(candidate,*args):
                self.evaluate(candidate)
                candidate.metrics.admissible_safe=candidate.command_speed<=.8
                return candidate
            m._evaluate_candidate=blocked
            self.assertIsNone(search(OccupancyField([],.2),m,native,shape,selected,0.,.8)[0])

    def test_recovery_pool_needs_three_distinct_continuous_safe_updates(self):
        manager=NS(_current_timestamp=1.,state='TAKEOVER',
                   _evaluate_all=lambda *a,**kw:'native_return',_make_result=lambda *a:a)
        ref=RiskSession.__new__(RiskSession)
        ref.manager=manager;ref.agent=NS(step=0,_recovery_candidate_installed=True)
        ref.pool_installed=False;ref.pool_step=None;ref.active=True
        ref.batch=(0,2);ref.streams=NS(stamps={'ego':1.,'rsu':1.},dual_fresh=True)
        ref.pool_signature=None;ref.pool_count=0;ref.pool_last_time=None
        candidate=NS(path=NS(name='field_offset_-0.85'),metrics=NS(admissible_safe=True),road_check={'ok':True})
        ref.continuation=lambda *a:(candidate,[],'safe')
        with tempfile.TemporaryDirectory() as temp:
            ref.pool_trace=Path(temp)/'pool.jsonl'
            ref.prepare()
            for step in range(3):
                ref.agent.step=step;manager._current_timestamp=1.+step*.2
                pool=[NS(path=NS(name='keep'))]
                self.assertEqual(manager._evaluate_all(pool,[]),'native_return')
                self.assertEqual(len(pool),2 if step==2 else 1)
                self.assertEqual(manager.state,'TAKEOVER')
                # A repeated pool evaluation in the same step is not a new observation.
                manager._evaluate_all([NS(path=NS(name='keep'))],[])
                self.assertEqual(ref.pool_count,step+1)
            ref.batch=(2,2)
            stopped=NS(command_speed=.05)
            arguments=(0,'NORMAL','planner','l0_safe_planner_owned',stopped,stopped,pool,[],None,0.)
            proposed=manager._make_result(*arguments)
            self.assertEqual(proposed[:4],(2,'REPLAN','recommended_trajectory','confirmed_field_nominal_stall_recovery'))
            self.assertIs(proposed[4],candidate)
            # Neither an emergency nor a semantic hold can use this entry.
            emergency=(3,'TAKEOVER','emergency_brake','hazard',*arguments[4:])
            hold=(2,'REPLAN','hold','blocker',*arguments[4:])
            self.assertEqual(manager._make_result(*emergency),emergency)
            self.assertEqual(manager._make_result(*hold),hold)
            ref.agent.step=4;manager._current_timestamp=2.
            pool=[NS(path=NS(name='keep'))];manager._evaluate_all(pool,[])
            self.assertEqual(len(pool),1)
            self.assertEqual(ref.pool_count,1)
            ref.active=False;ref.agent.step=5;manager._current_timestamp=2.2
            manager._evaluate_all([NS(path=NS(name='keep'))],[])
            self.assertEqual(ref.pool_count,0)

    def test_recovery_search_has_stricter_risk_and_speed_limits(self):
        m=self.manager()
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route);path.nominal_speed=.1
        selected=m._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        self.evaluate(selected)
        with patch.object(native,'validate_road',return_value={'ok':True}):
            chosen,_,_,rows=search(OccupancyField([],.2),m,native,route,selected,0.,0.,recovery=True)
            self.assertIsNotNone(chosen)
            self.assertLessEqual(chosen.command_speed,1.5)
            self.assertLess(next(r['peak'] for r in rows if r['gate']=='accepted'),.18)

    def test_preferred_stop_cannot_hide_current_confirmed_nonblocker_motion(self):
        candidate=NS(path=NS(name='field_offset'),moving=True,
                     metrics=NS(admissible_safe=True),road_check={'ok':True})
        stop=NS(moving=False)
        def native_choose(pool,*args):
            moving=[c for c in pool if c.moving]
            return (moving[0],'moving') if moving else (None,'non_blocker_no_keep_candidate')
        m=NS(_evaluate_all=lambda *a,**kw:None,_make_result=lambda *a:a,
             _choose_safe_candidate=native_choose,_confirmed_blocker=None,_l2_hazard_actor_id=None,
             _lane_change_execution_active=lambda:False,_post_bypass_active=False)
        ref=RiskSession.__new__(RiskSession);ref.manager=m
        ref.agent=NS(step=12,_recovery_candidate_installed=True)
        ref.pool_installed=False;ref.pool_step=12;ref.pool_candidate=candidate
        ref.pool_count=3;ref.active=True;ref.streams=NS(dual_fresh=True);ref.batch=(12,2)
        ref.prepare()
        self.assertIs(m._choose_safe_candidate([stop],stop,None)[0],candidate)
        for guard in ('stale','confirmation','blocker','vru','preferred_moving'):
            ref.streams.dual_fresh=True;ref.pool_count=3;m._confirmed_blocker=None;m._l2_hazard_actor_id=None
            other=NS(moving=True)
            pool=[stop]
            if guard=='stale':ref.streams.dual_fresh=False
            if guard=='confirmation':ref.pool_count=2
            if guard=='blocker':m._confirmed_blocker=NS(actor_id=3)
            if guard=='vru':m._l2_hazard_actor_id=9
            if guard=='preferred_moving':pool=[other]
            result=m._choose_safe_candidate(pool,stop,None)[0]
            self.assertIs(result,other if guard=='preferred_moving' else None,guard)

    def test_native_blocker_fallback_cannot_consume_a_continuation_before_corridor_proof(self):
        m=self.manager()
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route);path.nominal_speed=.8
        keep=m._combine_path_profile(path,native.MotionProfile('decel_0.40','decelerate',.4))
        pool=m._combine_path_profile(path,native.MotionProfile('cap_1.50','cruise',1.))
        self.evaluate(keep);self.evaluate(pool)
        keep.cost=1.;pool.cost=-10.
        blocker=NS(actor_id=3,actor_type='vehicle',actor_speed=0.)
        diag={'confirmed':True,'actor_speed':0.}
        # Reproduce the native fallback that selected the pool on GHO_Q10.
        self.assertIs(m._choose_blocker_candidate([keep,pool],blocker,diag)[0],pool)
        ref=RiskSession.__new__(RiskSession);ref.manager=m
        ref.agent=NS(step=544,_recovery_candidate_installed=True)
        ref.pool_installed=False;ref.pool_step=544;ref.pool_candidate=pool
        # Also cover the separate VRU selector, preserving its native inputs.
        observed=[]
        m._select_side_vru_l2_candidate=lambda candidates,*a:observed.append(list(candidates))
        ref.prepare()
        candidates=[keep,pool]
        self.assertIs(m._choose_blocker_candidate(candidates,blocker,diag)[0],keep)
        m._select_side_vru_l2_candidate(candidates,blocker,0.)
        self.assertEqual(observed,[[keep]])
        self.assertEqual(candidates,[keep,pool])
