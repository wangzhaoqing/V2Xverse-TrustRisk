"""Terminal map topology support without CARLA or any target actors."""
import copy
import math
from types import SimpleNamespace as NS
import unittest

import numpy as np

from variants.progressive_l2.l2_field.public_map_reference import (
    extend_terminal_reference,recover_terminal_reference,reference_array_sha256,
    RECOVERY_ENDPOINT_DISTANCE_M,INITIAL_DIRECTION_DOT)


class Location:
    def __init__(self,x=0.,y=0.,z=0.):self.x=x;self.y=y;self.z=z


class Transform:
    def __init__(self,x,y,forward=(0.,1.)):
        self.location=Location(x,y);self.forward=forward
    def get_forward_vector(self):return NS(x=self.forward[0],y=self.forward[1])
    def get_right_vector(self):return NS(x=-self.forward[1],y=self.forward[0])


class Waypoint:
    def __init__(self,x,y,forward=(0.,1.),junction=False,lane_type='Driving'):
        self.transform=Transform(x,y,forward);self.is_junction=junction;self.lane_type=lane_type
        self.road_id=1;self.section_id=0;self.lane_id=-1;self.successors=[];self.calls=[]
    def next(self,distance):self.calls.append(distance);return self.successors


class PublicMap:
    def __init__(self,anchor):self.anchor=anchor;self.queries=[]
    def get_waypoint(self,location,project_to_road):
        self.queries.append((location.x,location.y,location.z,project_to_road))
        return self.anchor


def local(points,transform):
    points=np.asarray(points);delta=points-np.array([transform.location.x,transform.location.y])
    forward=np.asarray(transform.forward);right=np.array([-forward[1],forward[0]])
    return np.column_stack((delta.dot(right),delta.dot(forward)))


class TerminalReferenceTests(unittest.TestCase):
    def setUp(self):
        self.ego=Transform(10.,5.)
        self.route=[dict(x=10.,y=float(y),z=0.) for y in np.linspace(0.,10.,41)]
        self.reference=local(np.array([[10.,y] for y in np.linspace(5.25,10.,20)]),self.ego)
        self.chain=[]
        for station in np.arange(0.,20.01,.25):
            curvature=.02;angle=curvature*station
            self.chain.append(Waypoint(10.+(1.-math.cos(angle))/curvature,
                10.+math.sin(angle)/curvature,(math.sin(angle),math.cos(angle))))
        for a,b in zip(self.chain,self.chain[1:]):a.successors=[b]
        self.map=PublicMap(self.chain[0])

    def run_extension(self,**kwargs):
        return extend_terminal_reference(self.reference,self.route,self.ego,self.map,local,**kwargs)

    def test_curved_unique_lane_appends_real_map_points_at_most_fifteen_metres(self):
        old=self.reference.copy();route=copy.deepcopy(self.route)
        extended,proof=self.run_extension()
        self.assertTrue(proof['extended'])
        self.assertLessEqual(proof['extension_arc_m'],15.+1e-7)
        self.assertGreater(proof['extension_arc_m'],14.7)
        self.assertGreater(proof['appended_world'][-1][0],12.)
        np.testing.assert_array_equal(extended[:len(old)],old)
        np.testing.assert_allclose(extended[len(old):],local(proof['appended_world'],self.ego))
        self.assertEqual(self.route,route)
        np.testing.assert_array_equal(self.reference,old)
        self.assertTrue(all(d==.25 for wp in self.chain for d in wp.calls))
        self.assertEqual(self.map.queries,[(10.,10.,0.,False)])

    def test_nonterminal_distance_does_not_query_map(self):
        extended,proof=self.run_extension(remaining_m=16.)
        self.assertFalse(proof['extended']);self.assertEqual(self.map.queries,[])
        np.testing.assert_array_equal(extended,self.reference)
        far_ego=Transform(10.,-10.)
        far_route=[dict(x=10.,y=float(y)) for y in range(-10,11)]
        _,proof=extend_terminal_reference(self.reference,far_route,far_ego,self.map,local,remaining_m=1.)
        self.assertFalse(proof['extended'])
        self.assertEqual(proof['reason'],'remaining_route_not_terminal')

    def test_reference_must_reach_actual_published_endpoint_with_matching_direction(self):
        self.reference[-1,0]+=.6
        _,proof=self.run_extension();self.assertEqual(proof['reason'],'reference_does_not_reach_published_endpoint')
        self.reference[-1,0]-=.6;self.reference[-2]=self.reference[-1]+[0.,.25]
        _,proof=self.run_extension();self.assertEqual(proof['reason'],'reference_endpoint_direction_mismatch')
        self.assertEqual(self.map.queries,[])

    def test_anchor_must_be_same_endpoint_driving_lane_and_direction(self):
        for change,reason in ((lambda wp:setattr(wp.transform.location,'x',11.),'map_anchor_far_from_published_endpoint'),
                              (lambda wp:setattr(wp,'lane_type','Sidewalk'),'published_endpoint_not_driving'),
                              (lambda wp:setattr(wp,'is_junction',True),'published_endpoint_is_junction'),
                              (lambda wp:setattr(wp.transform,'forward',(0.,-1.)),'map_anchor_direction_mismatch')):
            self.setUp();change(self.chain[0]);_,proof=self.run_extension()
            self.assertFalse(proof['extended']);self.assertEqual(proof['reason'],reason)

    def test_junction_or_ambiguity_stops_before_choosing_a_navigation_branch(self):
        self.chain[4].is_junction=True
        extended,proof=self.run_extension()
        self.assertEqual(proof['reason'],'successor_is_junction')
        self.assertEqual(len(extended)-len(self.reference),3)
        self.setUp();self.chain[2].successors.append(Waypoint(11.,11.))
        _,proof=self.run_extension()
        self.assertEqual(proof['reason'],'ambiguous_public_successor')
        self.assertEqual(len(proof['appended_world']),2)

    def test_backward_nondriving_and_disconnected_successors_stop(self):
        for replacement,reason in ((Waypoint(10.,10.25,(0.,-1.)),'successor_direction_mismatch'),
                                   (Waypoint(10.,10.25,lane_type='Sidewalk'),'successor_not_driving'),
                                   (Waypoint(10.,15.),'disconnected_or_backward_successor')):
            self.setUp();self.chain[0].successors=[replacement]
            _,proof=self.run_extension();self.assertFalse(proof['extended'])
            self.assertEqual(proof['reason'],reason)

    def test_shared_transform_is_used_even_with_rotated_ego(self):
        self.ego=Transform(8.,5.,forward=(1.,0.))
        self.reference=local(np.array([[10.,y] for y in np.linspace(5.25,10.,20)]),self.ego)
        extended,proof=self.run_extension(extension_m=2.)
        self.assertTrue(proof['extended'])
        np.testing.assert_allclose(extended[-1],local([proof['appended_world'][-1]],self.ego)[0])

    def test_invalid_support_request_is_rejected(self):
        for arguments in (dict(extension_m=16.),dict(step_m=.5),dict(remaining_m=float('nan'))):
            with self.assertRaises(ValueError):self.run_extension(**arguments)


class TerminalReferenceRecoveryTests(unittest.TestCase):
    def setUp(self):
        TerminalReferenceTests.setUp(self)
        self.ego=Transform(10.,9.6)

    def run_recovery(self):
        return recover_terminal_reference(self.route,self.ego,self.map,local)

    def test_terminal_suffix_and_curved_map_recover_forward_support_without_changing_goal(self):
        original=copy.deepcopy(self.route)
        reference,proof=self.run_recovery()
        self.assertTrue(proof['attempted']);self.assertTrue(proof['recovered'])
        self.assertEqual(proof['method'],'terminal_published_route_recovery_v1')
        self.assertEqual(proof['map_extension']['method'],
                         'unique_nonjunction_public_lane_endpoint_continuation_v1')
        self.assertEqual(proof['published_endpoint_world'],[10.,10.,0.])
        self.assertEqual(proof['base_world_xyz'][-1],[10.,10.,0.])
        self.assertEqual(self.route,original)
        self.assertTrue(proof['original_navigation_goal_unchanged'])
        self.assertTrue(proof['original_prediction_horizon_unchanged'])
        self.assertGreater(proof['map_extension']['appended_world'][-1][0],12.)
        self.assertLessEqual(proof['map_extension']['extension_arc_m'],15.)
        np.testing.assert_allclose(reference,local(proof['sampled_world_xy'],self.ego))
        self.assertEqual(proof['reference_sha256'],reference_array_sha256(reference))

    def test_passed_endpoint_clips_every_behind_station_and_interpolates_only_public_segments(self):
        self.ego=Transform(10.,10.35)
        reference,proof=self.run_recovery()
        self.assertTrue(proof['recovered'])
        projection=proof['support_projection']['station_m']
        self.assertGreater(proof['sample_stations_m'][0],projection)
        self.assertTrue(all(s>projection for s in proof['sample_stations_m']))
        support=np.asarray(proof['support_world_xy']);arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(support,axis=0),axis=1))]
        expected=np.column_stack([np.interp(proof['sample_stations_m'],arc,support[:,i]) for i in range(2)])
        np.testing.assert_allclose(expected,proof['sampled_world_xy'])
        self.assertGreater(reference[0,1],0.)
        self.assertTrue(proof['behind_source_is_provenance_only'])
        self.assertGreater(proof['base_world_xyz'][0][1]-self.ego.location.y,-11.)
        self.assertGreater(proof['first_tangent_forward'],.2)

    def test_far_past_before_or_side_pose_cannot_exploit_clamped_zero_remaining(self):
        for x,y in [(10.,12.001),(10.,7.999),(12.001,10.),(10.,1000.)]:
            self.setUp();self.ego=Transform(x,y)
            reference,proof=self.run_recovery()
            self.assertIsNone(reference);self.assertFalse(proof['recovered'])
            self.assertEqual(proof['reason'],'own_pose_not_near_published_endpoint')
            self.assertEqual(self.map.queries,[])
        self.setUp();self.ego=Transform(10.,10.+RECOVERY_ENDPOINT_DISTANCE_M)
        self.assertTrue(self.run_recovery()[1]['recovered'])

    def test_own_heading_and_shared_output_tangent_must_both_be_forward(self):
        for forward in [(0.,-1.),(math.sin(math.radians(21.)),math.cos(math.radians(21.)))]:
            self.setUp();self.ego=Transform(10.,9.6,forward=forward)
            reference,proof=self.run_recovery()
            self.assertIsNone(reference)
            self.assertEqual(proof['reason'],'own_heading_not_forward_on_terminal_route')
            self.assertLess(proof['own_heading_dot'],INITIAL_DIRECTION_DOT)
            self.assertEqual(self.map.queries,[])
        self.setUp()
        def reversed_conversion(points,transform):
            result=local(points,transform);result[:,1]*=-1.;return result
        reference,proof=recover_terminal_reference(self.route,self.ego,self.map,reversed_conversion)
        self.assertIsNone(reference)
        self.assertEqual(proof['reason'],'terminal_reference_first_tangent_not_forward')

    def test_ambiguous_or_junction_partial_extension_rejects_entire_recovery(self):
        for change,reason in [(lambda: setattr(self.chain[4],'is_junction',True),'successor_is_junction'),
                              (lambda: self.chain[4].successors.append(Waypoint(11.,11.25)),'ambiguous_public_successor')]:
            self.setUp();change();reference,proof=self.run_recovery()
            self.assertIsNone(reference);self.assertFalse(proof['recovered'])
            self.assertTrue(proof['map_extension']['extended'])
            self.assertEqual(proof['map_extension']['reason'],reason)
            self.assertEqual(proof['reason'],'terminal_map_extension_unavailable_or_ambiguous')

    def test_bad_endpoint_anchor_never_recovers(self):
        for change,reason in [(lambda: setattr(self.chain[0],'is_junction',True),'published_endpoint_is_junction'),
                              (lambda: setattr(self.chain[0],'lane_type','Sidewalk'),'published_endpoint_not_driving'),
                              (lambda: setattr(self.chain[0].transform.location,'x',11.),'map_anchor_far_from_published_endpoint'),
                              (lambda: setattr(self.chain[0].transform,'forward',(0.,-1.)),'map_anchor_direction_mismatch')]:
            self.setUp();change();reference,proof=self.run_recovery()
            self.assertIsNone(reference);self.assertEqual(proof['map_extension']['reason'],reason)
        self.setUp();self.map.anchor=None
        self.assertIsNone(self.run_recovery()[0])

    def test_valid_lane_end_before_ego_does_not_invent_forward_support(self):
        self.ego=Transform(10.,11.)
        self.chain[1].successors=[]
        reference,proof=self.run_recovery()
        self.assertIsNone(reference)
        self.assertEqual(proof['map_extension']['reason'],'public_lane_ended')
        self.assertEqual(proof['reason'],'insufficient_forward_terminal_map_support')

    def test_long_route_base_is_exact_original_suffix_and_preserves_hash(self):
        self.route=[dict(x=10.,y=float(y),z=0.) for y in np.arange(-40.,10.01,.25)]
        reference,proof=self.run_recovery()
        self.assertTrue(proof['recovered'])
        route=np.asarray([[p['x'],p['y'],p['z']] for p in self.route])
        np.testing.assert_array_equal(proof['base_world_xyz'],route[proof['base_start_index']:])
        self.assertEqual(proof['published_route_sha256'],reference_array_sha256(route))
        self.assertEqual(proof['base_world_xyz'][0][1],-6.25)
        self.assertTrue(np.isfinite(reference).all())

    def test_recorded_p14_560_pose_past_endpoint_recovers_with_public_map_double(self):
        # Real exhausted-provider counterexample pose/route. The test double
        # supplies map topology; native map/field/control replay is separate.
        self.route=[dict(x=x,y=y,z=0.) for x,y in [
            (209.9102783203125,-82.267333984375),
            (209.8986053466797,-83.26727294921875),
            (209.8869171142578,-84.26720428466797),
            (209.875244140625,-85.26713562011719)]]
        angle=math.radians(-82.05650329589844)
        self.ego=Transform(209.17564392089844,-85.62238311767578,
                           forward=(math.cos(angle),math.sin(angle)))
        direction=np.array([-.0116729736328125,-.9999313354492188]);direction/=np.linalg.norm(direction)
        endpoint=np.array([self.route[-1]['x'],self.route[-1]['y']])
        self.chain=[Waypoint(*(endpoint+station*direction),forward=tuple(direction))
                    for station in np.arange(0.,15.01,.25)]
        for a,b in zip(self.chain,self.chain[1:]):a.successors=[b]
        self.map=PublicMap(self.chain[0])
        reference,proof=self.run_recovery()
        self.assertTrue(proof['recovered'])
        self.assertLess(proof['endpoint_distance_m'],.8)
        self.assertEqual(proof['projected_remaining_m'],0.)
        self.assertGreater(reference[0,1],0.)
        self.assertGreater(proof['sampled_support_m'],14.)
        self.assertEqual(self.map.queries[0][:2],tuple(endpoint))

    def test_invalid_route_pose_and_conversion_fail_closed(self):
        for route in [[dict(x=10.,y=10.),dict(x=10.,y=10.)],
                      [dict(x=10.,y=9.),dict(x=float('nan'),y=10.)]]:
            with self.assertRaises(ValueError):
                recover_terminal_reference(route,self.ego,self.map,local)
        self.ego.location.x=float('nan')
        with self.assertRaises(ValueError):self.run_recovery()


if __name__=='__main__':
    unittest.main()
