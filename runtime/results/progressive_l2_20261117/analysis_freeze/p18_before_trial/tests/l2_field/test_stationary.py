import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from . import stationary_blocker as policy


class StaticBlockerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        lane=NS(key=(34,0,-3))
        road=NS(get_waypoint=lambda *a,**k:lane)
        pose=NS(location=NS(z=0.))
        ego=NS(get_transform=lambda:pose,get_world=lambda:NS(get_map=lambda:road))
        self.actor=NS(actor_id=1,actor_type='vehicle',current_right=0.,current_forward=20.,actor_speed=.1)
        self.manager=NS(_persistent_blocker_assessment=lambda *a:(None,dict(confirmed=False,reason='none')),
            _lane_change_execution_active=lambda:False,_post_bypass_active=False,_current_timestamp=0.,
            _current_ego_actor=ego,_lane_key=lambda wp:wp.key,
            _local_to_world=lambda xy,pose:xy,_make_carla_location=lambda *p:p,
            blocker_stationary_speed=.45,blocker_confirm_time=.8,blocker_forward_range=15.,decision_dt=.2)
        self.agent=NS(step=0)
        self.streams=NS(dual_fresh=True)
        self.manager._physical_predictions=[NS(track_id=1,label=0,confidence=.9,age=0.,source='perception_cv')]
        with patch.object(policy,'__file__',str(Path(self.temp.name)/'adapter'/'stationary.py')):
            policy.install(self.agent,self.manager,self.streams,lambda:self.streams.dual_fresh)
        self.baseline=NS(metrics=NS(actor_risks=[self.actor]))

    def tearDown(self):
        self.temp.cleanup()

    def tick(self,t,sources=('ego','rsu')):
        self.manager._current_timestamp=t
        self.streams.dual_fresh=set(sources)=={'ego','rsu'}
        return self.manager._persistent_blocker_assessment(self.baseline,2.)

    def test_observation_persists_before_entering_original_range(self):
        for t in (0.,.2,.4,.6,.8):
            self.assertIsNone(self.tick(t)[0])
        self.actor.current_forward=14.
        blocker,diag=self.tick(1.)
        self.assertIs(blocker,self.actor)
        self.assertTrue(diag['confirmed'])
        self.assertEqual(self.manager.blocker_confirm_time,.8)
        self.assertEqual(self.manager.blocker_forward_range,15.)

    def test_missing_source_restarts_confirmation(self):
        self.actor.current_forward=14.
        for t in (0.,.2,.4):
            self.tick(t)
        self.assertIsNone(self.tick(.6,('ego',))[0])
        for t in (.8,1.,1.2,1.4):
            self.assertIsNone(self.tick(t)[0])
        self.assertIs(self.tick(1.6)[0],self.actor)

    def test_lateral_or_moving_objects_do_not_become_static_blockers(self):
        self.actor.current_forward=14.
        for lateral,speed in [(2.,.1),(0.,1.)]:
            self.actor.current_right=lateral
            self.actor.actor_speed=speed
            for t in (0.,.2,.4,.6,.8,1.):
                self.assertIsNone(self.tick(t)[0])
