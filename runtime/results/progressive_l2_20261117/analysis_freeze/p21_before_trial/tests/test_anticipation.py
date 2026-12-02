import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

spec=importlib.util.spec_from_file_location('p5_candidate',str(Path(__file__).parent/'candidates/p5/route_progress.py'))
p5=importlib.util.module_from_spec(spec);spec.loader.exec_module(p5)


def validate_road(*args):return {'ok':True}


def actor():
    return NS(actor_id=1,actor_type='vehicle',current_path_relevant=True,route_reference_path_relevant=True,
              current_forward=18.,current_right=0.,actor_speed=.1,time_to_clear=float('inf'),
              blocker_occupancy_radius=1.,blocker_occupancy_reason='straight_ahead_route_reference_fallback')


def mode(**kwargs):
    value=dict(source='ego',label=0,track=1,hits=6,confidence=.8,age=0.,velocity=[0.,0.],xy=[0.,18.])
    value.update(kwargs);return value


class Manager:
    def __init__(self):
        self._current_timestamp=1.;self._current_ego_speed=2.;self._post_bypass_active=False
        self._route_reference=np.array([[0.,8.],[0.,16.]])
        self._current_ego_actor=NS(is_at_traffic_light=lambda:False)
        self.blocker_clear_time_threshold=2.;self.blocker_slow_speed_deficit=2.;self.blocker_confirm_time=.8
        self.desired_speed=5.;self.planner_dt=.2;self.native=None;self.native_safe=True
    def _persistent_blocker_assessment(self,*args):return self.native,dict(reason='none',confirmed=False)
    def _lane_change_execution_active(self):return False
    def _ego_in_junction(self,ego):return False
    def _dynamic_stop_distance(self,speed):return 2.
    def _ego_extent(self):return (2.,1.)
    def _evaluate_candidate(self,candidate,*args):
        candidate.metrics=NS(admissible_safe=self.native_safe,preferred_safe=self.native_safe)
        return candidate


class AnticipationTests(unittest.TestCase):
    def test_support_requires_stationary_route_vehicle_and_consistency(self):
        a=actor();self.assertIsNotNone(p5.anticipation_support(a,[mode()],2.))
        for key,value in [('actor_type','bicycle'),('current_right',2.),('current_path_relevant',False),
                          ('actor_speed',.8),('time_to_clear',1.)]:
            b=actor();setattr(b,key,value);self.assertIsNone(p5.anticipation_support(b,[mode()],2.))
        for bad in [mode(hits=2),mode(age=.5),mode(velocity=[1.,0.]),mode(confidence=.3)]:
            self.assertIsNone(p5.anticipation_support(a,[bad],2.))
        self.assertIsNone(p5.anticipation_support(a,[mode(),mode(source='rsu',velocity=[1.,0.])],2.))
        self.assertIsNone(p5.anticipation_support(a,[mode(),mode(source='rsu',label=1,xy=[0.,5.])],2.))

    def setup_agent(self,directory):
        manager=Manager();field=NS(modes=[mode()],peak=0.)
        field.evaluate=lambda *args:(0.,field.peak)
        streams=NS(dual_fresh=True,policy=NS(phase='driving'),origin=np.zeros(2),yaw=0.,
                   cloud=NS(for_ego=lambda *args:field))
        agent=NS(step=1,infer=NS(trust_risk_decision=[manager]),_risk_streams=streams)
        with patch.object(p5,'__file__',str(Path(directory)/'route_progress.py')):p5.install_anticipation(agent)
        baseline=NS(waypoints=np.zeros((10,2)),metrics=NS(actor_risks=[actor()]))
        return agent,manager,streams,field,baseline

    def test_confirm_then_stopped_does_not_lose_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            agent,m,s,f,base=self.setup_agent(d)
            for index in range(5):
                m._current_timestamp=1.+index*.2;agent.step=index
                a,diag=m._persistent_blocker_assessment(base,2. if index<4 else 0.)
                self.assertEqual(diag['confirmed'],index==4)
            self.assertEqual(a.actor_id,1)
            s.dual_fresh=False
            self.assertIsNone(m._persistent_blocker_assessment(base,0.)[0])

    def test_native_actor_and_red_signal_take_priority(self):
        with tempfile.TemporaryDirectory() as d:
            agent,m,s,f,base=self.setup_agent(d);m.native=actor()
            self.assertIs(m._persistent_blocker_assessment(base,2.)[0],m.native)
            m.native=None;m._current_ego_actor=NS(is_at_traffic_light=lambda:True,get_traffic_light_state=lambda:'Red')
            self.assertIsNone(m._persistent_blocker_assessment(base,2.)[0])

    def test_field_and_native_veto_both_remain_required(self):
        with tempfile.TemporaryDirectory() as d:
            agent,m,s,f,base=self.setup_agent(d)
            for index in range(5):
                m._current_timestamp=1.+index*.2;m._persistent_blocker_assessment(base,2.)
            c=NS(name='left+cruise',path=NS(lane_change=True,points=np.zeros((10,2))),
                 waypoints=np.zeros((10,2)),execution_bounds=[np.zeros((10,2))]*2)
            with patch.object(p5,'anticipation_boundary',return_value=True):
                f.peak=1.;m._evaluate_candidate(c,[]);self.assertFalse(c.metrics.admissible_safe)
                f.peak=0.;m.native_safe=False;m._evaluate_candidate(c,[]);self.assertFalse(c.metrics.admissible_safe)
                m.native_safe=True;m._evaluate_candidate(c,[]);self.assertTrue(c.metrics.admissible_safe)


if __name__=='__main__':unittest.main()
