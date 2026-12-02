"""Reject occupied-lane holds while certifying genuinely separated parked vehicles."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from .corridor import stationary_group, outside_route, outside_candidate_corridor, spatial_check
from .field import OccupancyField
from . import test_risk_planner as fixtures
from .risk_planner import RiskSession
from risk_field import ClearGate

native=fixtures.native


def tracks(x=3.,y=5.,yaw=0.):
    base=dict(label=0,xy=[[x,y]]*11,sigma=[.48]*11,extent=[2.2,1.],yaw=yaw,confidence=.9)
    return [dict(base,source='fused',id=3),
            dict(base,source='ego',id=4,group='ego/4+rsu/9',corroborated_stationary=True,hits=5),
            dict(base,source='rsu',id=9,group='ego/4+rsu/9',corroborated_stationary=True,hits=5)]


class CorridorTests(unittest.TestCase):
    def test_separated_box_and_front_vehicle_at_any_supported_distance(self):
        route=np.column_stack((np.zeros(20),np.linspace(.8,18.,20)))
        field=OccupancyField(tracks(),.2)
        proof=outside_route(stationary_group(field,3),route,(2.45,1.06))
        self.assertTrue(proof['ok'])
        for distance in (5.,12.):
            occupied=OccupancyField(tracks(0.,distance),.2)
            self.assertFalse(outside_route(stationary_group(occupied,3),route,(2.45,1.06))['ok'])

    def test_intruding_rotated_vehicle_and_missing_corroboration(self):
        route=np.column_stack((np.zeros(20),np.linspace(.8,18.,20)))
        field=OccupancyField(tracks(2.7,5.,np.pi/4),.2)
        self.assertFalse(outside_route(stationary_group(field,3),route,(2.45,1.06))['ok'])
        self.assertFalse(stationary_group(OccupancyField(tracks()[:2],.2),3))
        moving=tracks()
        moving[0]['xy']=np.column_stack((np.full(11,3.),np.linspace(5.,6.,11))).tolist()
        self.assertFalse(stationary_group(OccupancyField(moving,.2),3))

    def test_close_roadside_vehicle_needs_away_offset_and_front_vehicle_stays_blocked(self):
        route=np.column_stack((np.zeros(20),np.linspace(.8,18.,20)))
        group=stationary_group(OccupancyField(tracks(2.5),.2),3)
        self.assertFalse(outside_route(group,route,(2.45,1.06))['ok'])
        self.assertTrue(outside_candidate_corridor(group,route,(2.45,1.06),-.45)['ok'])
        self.assertFalse(outside_candidate_corridor(group,route,(2.45,1.06),.45)['ok'])
        front=stationary_group(OccupancyField(tracks(0.,12.),.2),3)
        self.assertFalse(outside_candidate_corridor(front,route,(2.45,1.06),-.85)['ok'])

    def test_asymmetric_current_views_keep_uncertainty_and_need_positive_support(self):
        observed=tracks()
        for t in observed[1:]:t['corroborated_stationary']=False
        observed[1]['confidence']=.53;observed[1]['sigma']=[.73]*11
        observed[2]['confidence']=.92
        field=OccupancyField(observed,.2)
        group=stationary_group(field,3)
        self.assertEqual(len(group),3)
        self.assertEqual(group[0]['sigma'][0],.73)
        observed[1]['confidence']=.49
        self.assertFalse(stationary_group(OccupancyField(observed,.2),3))
        observed[1]['confidence']=.6;observed[2]['confidence']=.6
        self.assertFalse(stationary_group(OccupancyField(observed,.2),3))

    def test_full_geometry_rejects_obstacle_beyond_short_slow_rollout(self):
        m=fixtures.RiskPlannerTests().manager()
        m._ego_extent=lambda:(2.45,1.06)
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('field_keep',route);path.nominal_speed=.2
        candidate=m._combine_path_profile(path,native.MotionProfile('creep','cruise',1.))
        prediction=NS(positions=np.array([[0.,8.]]*10))
        m._physical_predictions=[prediction]
        m._current_position=lambda *a:(np.array([0.,8.]),{})
        m._extent=lambda *a:((2.4,1.),0.)
        self.assertFalse(spatial_check(OccupancyField([],.2),candidate,m,native)['ok'])
        m._current_position=lambda *a:(np.array([4.,8.]),{})
        self.assertTrue(spatial_check(OccupancyField([],.2),candidate,m,native)['ok'])

    def test_hold_release_requires_confirmation_and_rejects_front_vehicle_and_vru(self):
        m=fixtures.RiskPlannerTests().manager();m._current_ego_speed=0.
        m._current_ego_actor=NS(is_at_traffic_light=lambda:False)
        m._confirmed_blocker=NS(actor_type='vehicle',actor_id=3)
        m._l2_hazard_actor_id=None
        m._current_waypoint_and_transform=lambda actor:(None,None,NS(is_junction=False),None)
        m._ego_extent=lambda:(2.45,1.06)
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        reference=np.column_stack((np.zeros(20),np.linspace(.8,18.,20)))
        path=native.PathCandidate('field_offset_-0.45_d3.0',route);path.nominal_speed=.55
        candidate=m._combine_path_profile(path,native.MotionProfile('creep','cruise',1.))
        ref=RiskSession.__new__(RiskSession);ref.manager=m;ref.module=native
        ref.agent=NS(step=0,_tr_recovery_route_path=lambda step:route)
        ref.streams=NS(dual_fresh=True);ref.last_shift=0.;ref.last_speed=0.
        ref.hold_gate=ClearGate();ref.hold_signature=None;ref.hold_active_actor=None
        selected=NS(command_speed=0.)
        record=dict(gate='accepted',path=candidate.name,shift=0.,xy=candidate.waypoints.tolist())
        def ranked(*args,**kwargs):
            self.assertTrue(kwargs['admit'](candidate)['ok'])
            return candidate,-.45,{'peak':0.},[record]
        with patch.object(native,'connected_reference',return_value=(reference,'connected')), \
             patch('l2_field.risk_planner.spatial_check',return_value=dict(ok=True)), \
             patch('l2_field.risk_planner.search',side_effect=ranked) as rank:
            for step in range(3):
                candidate.path.name='field_offset_-0.45_d'+str((3.,4.5,6.)[step])
                ref.agent.step=step;ref.batch=(step,2);m._current_timestamp=step*.2;ref.frame={}
                chosen,_,_=ref.recover_roadside_hold(OccupancyField(tracks(),.2),selected)
                self.assertEqual(chosen is candidate,step==2)
            self.assertEqual(rank.call_args[1]['speed_limit'],1.)
            self.assertTrue(rank.call_args[1]['navigation_only'])
            self.assertEqual(ref.hold_active_actor,3)
            m._current_timestamp=.6;ref.agent.step=3;ref.batch=(3,2)
            self.assertIsNone(ref.recover_roadside_hold(OccupancyField(tracks(0.,12.),.2),selected)[0])
            m._l2_hazard_actor_id=8
            self.assertIsNone(ref.recover_roadside_hold(OccupancyField(tracks(),.2),selected)[0])
            m._l2_hazard_actor_id=None;selected.vru_hazard_actor_id=8
            self.assertIsNone(ref.recover_roadside_hold(OccupancyField(tracks(),.2),selected)[0])
            self.assertEqual(m.state,'NORMAL')
