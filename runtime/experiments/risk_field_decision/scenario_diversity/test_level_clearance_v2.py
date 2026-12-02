"""Exercise post-arbitration state and the field's handoff/re-entry contract."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from level_clearance_v2 import ClearanceLatch, install


class ClearanceTest(unittest.TestCase):
    def test_gaps_and_nonmonotonic_clocks_restart_observation(self):
        for jump in (4., -2.):
            state = ClearanceLatch()
            state.update(0., 2, False)
            state.update(.2, 0, True)
            result = state.update(jump, 0, True)
            self.assertEqual(result, (2, 'l2_clearance_observation', 0.))

    def test_warning_missing_or_unsafe_evidence_interrupts_clearance(self):
        for level, safe in [(0,False),(1,False),(2,False),(3,False)]:
            state=ClearanceLatch()
            state.update(0., 2, False)
            for i in range(1,16):
                self.assertEqual(state.update(i*.2, 0, True)[0],2)
            self.assertEqual(state.update(3.2,level,safe)[0],max(2,level))
            self.assertEqual(state.update(3.4,0,True)[2],0.)
            for i in range(1,15):
                self.assertEqual(state.update(3.4+i*.2,0,True)[0],2)
            effective, reason, held = state.update(6.4,0,True)
            self.assertEqual((effective,reason),(0,'continuous_clear_release'))
            self.assertAlmostEqual(held,3.)

    def setUp(self):
        self.trial = tempfile.TemporaryDirectory()
        self.addCleanup(self.trial.cleanup)
        env=patch.dict(os.environ,DIVERSITY_TRIAL=self.trial.name,DIVERSITY_LEVEL_PERSISTENCE='1')
        env.start();self.addCleanup(env.stop)
        self.session=NS(active=False,frame=None,streams=NS(dual_fresh=True))
        self.item=NS(metrics=NS(admissible_safe=True,collision_free=True))
        self.agent=NS(step=0,_l2_field_session=self.session)
        self.calls=[]
        def field_plan(level,*args):
            session=self.session
            session.frame=None
            if level==2:
                session.active=True
                session.frame={'gate':'selected','field_built':True}
            elif session.active:
                # The frozen native field writes handoff only after independent
                # collision, backup, road and prefix certificates pass.
                self.calls.append(self.agent.step)
                session.frame=dict(gate='handoff',field_built=True,handoff=dict(
                    step=self.agent.step,alignment={'ok':True},candidate={'contact':{'ok':True}}))
                session.active=False
        def base(level,state,mode,reason,selected,*args):
            self.assertIs(selected,self.item)
            self.manager.level=level
            self.manager.state=state
            return NS(level=level,state=state,control_mode=mode,selected=selected)
        self.manager=NS(progressive_field_plan=field_plan,_base__make_result=base,
            _baseline_l0_allowed=lambda baseline:True,_post_bypass_active=False,
            _lane_change_execution_active=lambda:False)
        self.agent.infer=NS(trust_risk_decision=[self.manager])
        install(self.agent)

    def tick(self,step,level,contributors=2):
        self.agent.step=step
        self.manager._current_timestamp=step*.2
        self.session.batch=(step,contributors)
        self.manager.progressive_field_plan(level,'','','',self.item,self.item)
        mode='emergency_brake' if level==3 else 'planner'
        return self.manager._base__make_result(level,'NORMAL',mode,'raw',self.item,self.item,
                                              [],[],None,1.)

    def test_recheck_each_frame_and_release_without_changing_control(self):
        self.tick(0,2)
        for step in range(1,16):
            result=self.tick(step,0)
            self.assertEqual((result.level,result.state,result.control_mode),(2,'REPLAN','planner'))
            self.assertTrue(self.session.active)
            self.assertTrue(result.temporal_state['field_handoff_checked'])
        result=self.tick(16,0)
        self.assertEqual(result.level,0)
        self.assertFalse(self.session.active)
        self.assertAlmostEqual(result.temporal_state['clear_seconds'],3.)
        self.assertEqual(self.calls,list(range(1,17)))
        row=json.loads((Path(self.trial.name)/'level_transitions.jsonl').read_text().splitlines()[-1])
        self.assertEqual(result.temporal_state,row)

    def test_l3_interrupt_cannot_be_converted_to_moving_proposal(self):
        self.tick(0,2);self.tick(1,0)
        self.assertTrue(self.session.active)
        emergency=self.tick(2,3)
        self.assertEqual((emergency.level,emergency.control_mode),(3,'emergency_brake'))
        self.assertFalse(self.session.active)
        self.assertEqual(self.calls,[1])

    def test_stale_or_single_source_batch_invalidates_clear_clock(self):
        self.tick(0,2);self.tick(1,0);self.tick(2,0)
        self.assertEqual(self.tick(3,0,1).temporal_state['clear_seconds'],0.)
        self.session.streams.dual_fresh=False
        self.assertFalse(self.tick(4,0).temporal_state['normal_safe'])
        self.session.streams.dual_fresh=True
        self.assertEqual(self.tick(5,0).temporal_state['clear_seconds'],0.)


if __name__=='__main__':
    unittest.main()
