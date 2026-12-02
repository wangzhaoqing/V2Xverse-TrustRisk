"""Regression checks for the world-anchored L2 occupancy overlay."""
import math
import unittest
from types import SimpleNamespace as NS

import numpy as np
import pygame
from bev.risk_layer import RiskLayer, peak_grid, CUTOFF
from bev.leaderboard_view import active_field, status_packet, save_selection
from l2_field.field import OccupancyField


def track():
    return dict(xy=[[2.,4.],[3.,5.],[4.,6.]],sigma=[.35,.45,.6],
                yaw=.52,extent=[1.8,.8],confidence=.8)


class RiskOverlayTest(unittest.TestCase):
    def test_status_holds_final_level_and_uses_current_snapshot_speed(self):
        snap=NS(frame=40,find=lambda actor:NS(get_velocity=lambda:NS(x=3.,y=4.,z=0.)))
        ego=NS(get_world=lambda:NS(get_snapshot=lambda:snap))
        agent=NS(step=8)
        result=NS(level=3,planner_dt=.2,baseline_metrics=NS(critical_actor=None))
        save_selection(agent,ego,result)
        snap.frame=43
        status=status_packet(agent,snap,7)
        self.assertEqual(status,dict(level=3,decision_step=8,decision_frame=40,speed_mps=5.))
        snap.find=lambda actor:NS(get_velocity=lambda:NS(x=0.,y=0.,z=0.))
        self.assertEqual(status_packet(agent,snap,7)['speed_mps'],0.)
        self.assertEqual(status_packet(agent,snap,7)['level'],3)

    def test_bootstrap_and_future_decision_do_not_invent_l0(self):
        snap=NS(frame=40,find=lambda actor:NS(get_velocity=lambda:NS(x=0.,y=0.,z=0.)))
        agent=NS()
        self.assertIsNone(status_packet(agent,snap,7)['level'])
        agent._bev_status=dict(level=2,decision_step=8,decision_frame=41)
        self.assertIsNone(status_packet(agent,snap,7)['level'])
        snap.find=lambda actor:None
        self.assertIsNone(status_packet(agent,snap,7))

    def test_knot_envelope_and_duplicate_hypothesis(self):
        x,y = np.meshgrid(np.arange(-9,11,.2),np.arange(-5,15,.2))
        tr = track()
        expected = np.maximum.reduce([OccupancyField([tr],.2).query(x,y,t) for t in (0.,.2,.4)])
        actual = peak_grid([tr,tr],.2,.4,x,y)
        np.testing.assert_array_equal(actual[expected>=CUTOFF],expected[expected>=CUTOFF])
        self.assertTrue(np.all(actual[expected<CUTOFF]<CUTOFF))

    def test_rotated_world_raster_and_clear(self):
        roads = NS(scale=9.,origin=(0.,0.),pixel=lambda x,y:(int(round(9*x)),int(round(9*y))))
        angle = math.radians(53)
        basis = np.array([[-math.sin(angle),math.cos(angle)],[math.cos(angle),math.sin(angle)]])
        origin = np.array([20.,20.])
        packet = dict(origin=origin,basis=basis,frame=5,dt=.2,horizon=.4,tracks=[track()])
        layer = RiskLayer()
        tile = pygame.Surface((500,500))
        crop = tile.get_rect()
        layer.paint(tile,crop,roads,packet)
        surface = layer.surface
        position = origin+basis.dot(track()['xy'][-1])
        px,py = roads.pixel(*position)
        self.assertGreater(surface.get_at((px-layer.left,py-layer.top)).a,200)
        crop.move_ip(15,-3)
        layer.paint(tile,crop,roads,packet)
        self.assertIs(layer.surface,surface)
        layer.paint(tile,crop,roads,None)
        self.assertIsNone(layer.surface)

    def test_handoff_expiry_and_escalation(self):
        agent = NS(step=8,_bev_field=dict(frame=40,step=8,ego=3,expires=2.2),
                   _l2_field_session=NS(world_frame=40,pending=dict(
                       step=8,level=2,field_built=True,gate='selected')))
        snap = NS(frame=42,timestamp=NS(elapsed_seconds=2.1))
        self.assertIs(active_field(agent,snap,NS(id=3)),agent._bev_field)
        snap.timestamp.elapsed_seconds = 2.2
        self.assertIsNone(active_field(agent,snap,NS(id=3)))
        snap.timestamp.elapsed_seconds = 2.1
        agent._l2_field_session.pending['level'] = 3
        self.assertIsNone(active_field(agent,snap,NS(id=3)))
