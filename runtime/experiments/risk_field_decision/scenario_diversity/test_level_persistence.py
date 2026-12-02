import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import sys

from level_persistence import Persistence, install, stopped_hold_safe


class TemporalDecisionTest(unittest.TestCase):
    def test_stationary_l2_hold_still_applies_full_physical_brake(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'simulation/leaderboard'))
        from team_code.v2x_controller import V2X_Controller
        config=dict(turn_KP=1.,turn_KI=.2,turn_KD=.1,turn_n=5,
                    speed_KP=5.,speed_KI=1.,speed_KD=.1,speed_n=20,
                    collision_buffer=[2.5,1.2],detect_threshold=.04,
                    max_speed=8.,clip_delta=.35,max_throttle=.75,brake_ratio=1.1,
                    brake_speed=.1)
        controls=[]
        for mode in ('emergency_brake','controlled_stop'):
            controller=V2X_Controller(config)
            controls.append(controller.run_step(dict(speed=.05,waypoints=[[0.,0.]]*10,
                target=[0.,-5.],trust_risk_active=True,trust_risk_enabled=True,
                trust_risk_physical_execution=True,trust_risk_command_speed=0.,
                trust_risk_brake_steer=.15,trust_risk_control_mode=mode))[:3])
        self.assertEqual(controls[0],controls[1])
        self.assertEqual(controls[1],(.15,0.,True))

    def test_normal_driving_does_not_start_l2(self):
        state=Persistence()
        self.assertEqual(state.update(0.,0,True,False)[0],0)
        self.assertEqual(state.update(2.,1,False,False)[0],1)

    def test_l2_needs_three_continuous_clear_seconds(self):
        state=Persistence()
        self.assertEqual(state.update(0.,2,False,False)[0],2)
        for t in (1.,2.,3.99):self.assertEqual(state.update(t,0,True,False)[0],2)
        self.assertEqual(state.update(4.,0,True,False),(0,'continuous_clear_release'))

    def test_warning_and_new_l2_reset_clearance(self):
        state=Persistence()
        state.update(0.,2,False,False);state.update(1.,0,True,False)
        state.update(3.,1,False,False)
        self.assertEqual(state.update(4.,0,True,False)[0],2)
        state.update(6.,2,False,False)
        self.assertEqual(state.update(7.,0,True,False)[0],2)
        self.assertEqual(state.update(9.9,0,True,False)[0],2)
        self.assertEqual(state.update(10.,0,True,False)[0],0)

    def test_emergency_has_no_escalation_delay(self):
        state=Persistence();state.update(0.,2,False,False)
        state.update(1.,0,True,False)
        self.assertEqual(state.update(1.1,3,False,False),(3,'emergency_preserved'))

    def test_safe_hold_requires_continuous_confirmation(self):
        state=Persistence()
        self.assertEqual(state.update(0.,3,False,True)[0],3)
        state.update(.5,3,False,False)
        self.assertEqual(state.update(.6,3,False,True)[0],3)
        self.assertEqual(state.update(1.19,3,False,True)[0],3)
        self.assertEqual(state.update(1.2,3,False,True)[0],2)
        self.assertEqual(state.update(1.3,3,False,False)[0],3)

    def test_clock_reversal_cannot_release(self):
        state=Persistence();state.update(10.,2,False,False)
        state.update(11.,0,True,False)
        self.assertEqual(state.update(1.,0,True,False)[0],2)
        self.assertEqual(state.update(3.9,0,True,False)[0],2)
        with self.assertRaises(ValueError):state.update(float('nan'),0,True,False)

    def test_unsafe_moving_or_imminent_stops_remain_l3(self):
        manager=NS(_lane_change_execution_active=lambda:False,_post_bypass_active=False,
                   _immediate_takeover_needed=lambda baseline,speed:False)
        selected=NS(moving=False,command_speed=0.,metrics=NS(admissible_safe=True,collision_free=True))
        self.assertTrue(stopped_hold_safe(manager,selected,None,0.,'hold_stop_until_release_confirmed'))
        for reason in ('final_trajectory_rejected:x','progressive_no_certified_motion:x','ghost_vru_direct_l3:x'):
            self.assertFalse(stopped_hold_safe(manager,selected,None,0.,reason))
        self.assertFalse(stopped_hold_safe(manager,selected,None,.2,'wait'))
        selected.metrics.collision_free=False
        self.assertFalse(stopped_hold_safe(manager,selected,None,0.,'wait'))
        selected.metrics.collision_free=True
        manager._immediate_takeover_needed=lambda baseline,speed:True
        self.assertFalse(stopped_hold_safe(manager,selected,None,0.,'wait'))

    def test_final_commit_keeps_same_motion_and_real_state(self):
        calls=[]
        def commit(*args):
            calls.append(args)
            return NS(level=args[0])
        manager=NS(_base__make_result=commit,_current_timestamp=0.,
                   _baseline_l0_allowed=lambda baseline:True,
                   _lane_change_execution_active=lambda:False,_post_bypass_active=False)
        agent=NS(infer=NS(trust_risk_decision=[manager]))
        candidate=NS(metrics=NS(admissible_safe=True))
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,
                DIVERSITY_TRIAL=folder,DIVERSITY_LEVEL_PERSISTENCE='1'):
            install(agent)
            manager._base__make_result(2,'REPLAN','recommended_trajectory','risk',candidate,candidate,[],[],None,3.)
            manager._current_timestamp=1.
            result=manager._base__make_result(0,'NORMAL','planner','clear',candidate,candidate,[],[],None,3.)
            self.assertEqual(result.level,2)
            self.assertEqual(calls[-1][1:3],('REPLAN','planner'))
            self.assertIs(calls[-1][4],candidate)
            self.assertEqual(result.temporal_state['raw_level'],0)


if __name__=='__main__':unittest.main()
