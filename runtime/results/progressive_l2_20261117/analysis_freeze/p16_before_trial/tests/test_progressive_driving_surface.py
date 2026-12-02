"""Whole effective-body Driving coverage remains a separate sampled hard gate."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from variants.progressive_l2.l2_field import bypass
from variants.progressive_l2.l2_field.driving_surface import (
    certify_driving_surface,_pose_plan,_body_grid,CONTRACT,GRID_LAYOUT,GRID_INSIDE_RULE)
from variants.progressive_l2.l2_field.road_horizon import array_sha256
from variants.progressive_l2.l2_field.contact import _model


class Road:
    def __init__(self,hole=None,z=0.,mixed=False):self.hole=hole;self.z=z;self.mixed=mixed;self.calls=0
    def get_waypoint(self,location,project_to_road=False):
        self.calls+=1
        if not project_to_road and self.hole is not None and self.hole(location.x,location.y):return None
        wp=NS(road_id=1,section_id=0,lane_id=1,lane_type='Driving',
            is_junction=self.mixed and location.y<1.,lane_width=3.5,
            transform=NS(location=NS(x=location.x,y=location.y,z=self.z)))
        wp.get_left_lane=lambda:None;wp.get_right_lane=lambda:None
        return wp


class SurfaceTests(unittest.TestCase):
    @staticmethod
    def candidate(fast=1.,curve=False):
        stations=np.linspace(.1,4.,40)
        geometry=np.column_stack((.04*stations**2 if curve else np.zeros(len(stations)),stations))
        full=np.vstack(([0.,0.],geometry));arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(full,axis=0),axis=1))]
        def timed(speed):
            distance=np.arange(1,11)*.2*speed
            return np.column_stack([np.interp(distance,arc,full[:,axis]) for axis in (0,1)])
        return NS(path=NS(points=geometry),waypoints=timed(.6),execution_bounds=[timed(.2),timed(fast)])

    def fixture(self,**options):
        road=Road(**options)
        pose=NS(location=NS(x=0.,y=0.,z=0.),get_forward_vector=lambda:NS(x=0.,y=1.),
                get_right_vector=lambda:NS(x=1.,y=0.))
        manager=NS(planner_dt=.2,_current_timestamp=1.,_road_validation_context=(road,pose),
            _local_to_world=lambda points,transform:np.asarray(points,dtype=float).copy(),
            _make_carla_location=lambda x,y,z:NS(x=x,y=y,z=z),
            _lane_type_is_driving=lambda wp:wp is not None and wp.lane_type=='Driving',
            _lane_boundary_allows=lambda *args:(False,dict(type='solid',lane_change='none')),
            _adjacent_lane_valid=lambda *args:(False,'forbidden',None))
        actor=NS(get_transform=lambda:pose,get_world=lambda:NS(get_map=lambda:road))
        return manager,actor,road

    def test_complete_mixed_junction_and_ordinary_driving_grid_can_pass(self):
        m,a,road=self.fixture(mixed=True);context=m._road_validation_context
        result=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['contract'],CONTRACT)
        self.assertEqual(result['grid_layout'],GRID_LAYOUT)
        self.assertEqual(result['world_grid_origin_xy'],[0.,0.])
        self.assertEqual(result['inside_rule'],GRID_INSIDE_RULE)
        self.assertIs(m._road_validation_context,context)
        self.assertEqual(result['poses_checked'],result['poses_planned'])
        self.assertEqual(result['query_requests'],result['planned_query_points'])
        self.assertEqual(result['actual_raw_map_queries'],road.calls)
        self.assertEqual(result['query_requests'],result['resolver_calls']+result['query_cache_hits'])
        self.assertTrue(all(b['query_requests']==b['query_points'] and b['driving_queries']==b['query_points']
                            and b['ok'] for b in result['body_checks']))
        self.assertEqual(result['local_poses'][0],[0.,0.,0.])
        self.assertEqual(result['effective_extent'],[.4,.2])
        self.assertEqual(result['local_poses_sha256'],array_sha256(result['local_poses']))
        self.assertEqual(result['planned_grid_points'],sum(b['grid_points'] for b in result['body_checks']))
        self.assertEqual(result['planned_query_points'],sum(b['query_points'] for b in result['body_checks']))

    def test_interior_is_exact_world_lattice_and_true_oriented_body_only(self):
        center=np.array([.023,.047]);heading=np.array([.6,.8]);right=np.array([-.8,.6])
        grid,queries,metadata=_body_grid(center,heading,(.4,.2))
        self.assertGreater(len(grid),0)
        # Lattice phase is fixed in world XY; moving the body does not move
        # its overlapping interior samples by the same displacement.
        np.testing.assert_allclose(grid/.1,np.round(grid/.1),atol=1e-14)
        self.assertTrue(np.all(np.abs((grid-center).dot(heading))<=.4))
        self.assertTrue(np.all(np.abs((grid-center).dot(right))<=.2))
        moved,_,_=_body_grid(center+np.array([.003,0.]),heading,(.4,.2))
        common=set(map(tuple,grid))&set(map(tuple,moved))
        self.assertGreater(len(common),len(grid)*.8)
        corners=np.array([center+a*.4*heading+b*.2*right for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
        np.testing.assert_array_equal(queries[:4],corners)
        np.testing.assert_array_equal(queries[4],center)
        # Non-lattice corners remain the exact physical points; they are not
        # replaced by neighbouring cached world cells.
        self.assertGreater(np.max(np.abs(queries[:4]/.1-np.round(queries[:4]/.1))),.01)
        self.assertEqual(metadata['grid_shape'],[
            metadata['world_index_range'][1]-metadata['world_index_range'][0]+1,
            metadata['world_index_range'][3]-metadata['world_index_range'][2]+1])
        boundary=queries[:metadata['boundary_query_points']]
        for axis,half,other,span in ((heading,.4,right,.2),(right,.2,heading,.4)):
            for side in (-1,1):
                edge=boundary[np.abs((boundary-center).dot(axis)-side*half)<1e-12]
                stations=np.sort((edge-center).dot(other))
                self.assertLessEqual(np.max(np.diff(stations)),.1+1e-12)
                self.assertAlmostEqual(stations[0],-span)
                self.assertAlmostEqual(stations[-1],span)

    def test_lattice_cache_never_rounds_a_nearby_exact_corner_to_driving_point(self):
        m,a,road=self.fixture()
        passed=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertTrue(passed['ok'])
        # Distinct own pose must invalidate the frame context even though
        # almost all interior lattice points coincide in world coordinates.
        pose=m._road_validation_context[1]
        pose.location.x=.003
        m._local_to_world=lambda points,transform:np.asarray(points,dtype=float)+[.003,0.]
        road.hole=lambda x,y:abs(x-.203)<1e-10 and abs(y+.4)<1e-10
        failed=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['query_requests'],1)
        self.assertEqual(failed['failure']['world_xy'],[.203,-.4])
        self.assertEqual(failed['query_cache_hits'],0)

    def test_corner_fails_early_without_claiming_unqueried_body_or_poses_driving(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x-.2)<.01 and abs(y+.4)<.01)
        result=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertFalse(result['ok']);self.assertEqual(result['reason'],'outside_driving_surface')
        self.assertEqual(result['poses_checked'],1)
        self.assertEqual(result['query_requests'],1)
        self.assertLess(result['query_requests'],result['planned_query_points'])
        self.assertEqual(result['failure']['query_index'],0)
        self.assertEqual(result['failure']['world_xy'],[.2,-.4])

    def test_interior_hole_is_rejected_when_corners_center_and_edges_are_driving(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x-.1)<.015 and abs(y-.1)<.015)
        result=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertFalse(result['ok']);self.assertEqual(result['reason'],'outside_driving_surface')
        self.assertGreater(result['failure']['query_index'],5)
        self.assertGreater(result['body_checks'][0]['driving_queries'],5)
        self.assertIsNone(result['failure']['lookup']['waypoint'])

    def test_complete_effective_width_is_not_reduced_by_native_boundary_allowance(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x)>.15)
        candidate=self.candidate()
        self.assertTrue(certify_driving_surface(m,candidate,a,(.4,.1))['ok'])
        effective=certify_driving_surface(m,candidate,a,(.4,.2))
        self.assertFalse(effective['ok'])
        self.assertEqual(effective['effective_extent'],[.4,.2])

    def test_wrong_elevation_is_rejected_and_does_not_become_a_junction_exception(self):
        m,a,_=self.fixture(z=.6,mixed=True)
        result=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'],'wrong_driving_surface_elevation')
        self.assertEqual(result['failure']['lookup']['z_error_m'],.6)

    def test_pose_headings_are_the_contact_model_including_profile_clock_and_origin(self):
        candidate=self.candidate(curve=True)
        model,prefix,horizon,poses,sources=_pose_plan(candidate,.2,(.4,.2))
        contact=_model(candidate,.2,(.4,.2))
        np.testing.assert_array_equal(model['geometric_angles'],contact['geometric_angles'])
        for i,angle in enumerate(contact['geometric_angles']):
            if contact['arc'][i]>horizon['maximum_progress_m']:continue
            self.assertTrue(any('geometry_segment_'+str(i) in names and pose[2]==angle
                                for pose,names in zip(poses,sources)))
        for role in ('nominal_contact_clock','slow_contact_clock','fast_contact_clock'):
            self.assertTrue(any(role in names for names in sources))
        self.assertEqual(poses[0].tolist(),[0.,0.,0.])
        self.assertGreater(len(poses),len(prefix))

    def test_cache_is_exact_frame_pose_extent_and_does_not_omit_new_fast_support(self):
        m,a,road=self.fixture(hole=lambda x,y:y>2.45)
        first=certify_driving_surface(m,self.candidate(fast=1.),a,(.4,.2))
        self.assertTrue(first['ok'],first)
        before=road.calls
        second=certify_driving_surface(m,self.candidate(fast=1.),a,(.4,.2))
        self.assertTrue(second['ok'])
        self.assertEqual(second['actual_raw_map_queries'],0)
        self.assertEqual(second['query_cache_hits'],second['query_requests'])
        self.assertEqual(road.calls,before)
        faster=certify_driving_surface(m,self.candidate(fast=1.5),a,(.4,.2))
        self.assertFalse(faster['ok'])
        self.assertGreater(faster['maximum_progress_m'],first['maximum_progress_m'])
        self.assertGreater(faster['actual_raw_map_queries'],0)
        m._current_timestamp=1.2
        again=certify_driving_surface(m,self.candidate(fast=1.),a,(.4,.2))
        self.assertTrue(again['ok']);self.assertGreater(again['actual_raw_map_queries'],0)

    def test_unknown_map_resolver_and_invalid_execution_fail_closed(self):
        m,a,road=self.fixture()
        class Unknown:
            pass
        with mock.patch.object(bypass,'LaneFootprintMap',Unknown):
            result=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertFalse(result['ok']);self.assertEqual(result['reason'],'driving_surface_unavailable')
        self.assertEqual(road.calls,0)
        candidate=self.candidate();candidate.execution_bounds=candidate.execution_bounds[:1]
        self.assertFalse(certify_driving_surface(m,candidate,a,(.4,.2))['ok'])
        self.assertFalse(certify_driving_surface(m,self.candidate(),None,(.4,.2))['ok'])
        self.assertFalse(certify_driving_surface(m,self.candidate(),a,(.4,0.))['ok'])


if __name__=='__main__':unittest.main()
