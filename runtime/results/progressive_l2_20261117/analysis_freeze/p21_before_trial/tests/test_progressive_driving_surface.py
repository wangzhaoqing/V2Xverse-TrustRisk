"""Whole effective-body Driving coverage remains a separate sampled hard gate."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from variants.progressive_l2.l2_field import bypass
from variants.progressive_l2.l2_field import driving_surface as surface
from variants.progressive_l2.l2_field.driving_surface import (
    certify_driving_surface as certify_wrapper,_certify_body_surface,_initial_margin_recovery,
    _pose_plan,_body_grid,CONTRACT,BODY_CONTRACT,GRID_LAYOUT,GRID_INSIDE_RULE)
from variants.progressive_l2.l2_field.road_horizon import array_sha256
from variants.progressive_l2.l2_field.contact import _model


def scalar_p20_query_oracle(manager,resolver,counter,cache,queries,z):
    """Frozen P20 scalar query/accounting order, independent of batching."""
    body=dict(query_requests=0,query_cache_hits=0,resolver_calls=0,
        actual_raw_map_queries=0,driving_queries=0,maximum_z_error_m=0.,failure=None)
    for query_index,point in enumerate(queries):
        result,hit,calls=surface._lookup(manager,resolver,counter,cache,point,z)
        body['query_requests']+=1;body['query_cache_hits']+=int(hit)
        body['resolver_calls']+=int(not hit);body['actual_raw_map_queries']+=calls
        if result['driving']:body['driving_queries']+=1
        if result['z_error_m'] is not None:
            body['maximum_z_error_m']=max(body['maximum_z_error_m'],result['z_error_m'])
        reason=('outside_driving_surface' if not result['driving'] else
                'wrong_driving_surface_elevation' if result['z_error_m']>surface.MAX_ROAD_Z_ERROR_M else None)
        if reason:
            body['failure']=dict(reason=reason,query_index=query_index,world_xy=point.tolist(),lookup=result)
            break
    return body


def certify_driving_surface(manager,candidate,actor,extent):
    return _certify_body_surface(manager,candidate,actor,extent,'tracking_effective')


class Road:
    def __init__(self,hole=None,z=0.,mixed=False):self.hole=hole;self.z=z;self.mixed=mixed;self.calls=0
    def get_waypoint(self,location,project_to_road=False):
        self.calls+=1
        if not project_to_road and self.hole is not None and self.hole(location.x,location.y):return None
        wp=NS(road_id=1,section_id=0,lane_id=1,lane_type='Driving',
            is_junction=self.mixed and location.y<1.,lane_width=3.5,
            transform=NS(location=NS(x=location.x,y=location.y,
                z=self.z(location.x,location.y) if callable(self.z) else self.z)))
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
        manager._ego_extent=lambda:(.4,.1)
        actor=NS(get_transform=lambda:pose,get_world=lambda:NS(get_map=lambda:road))
        return manager,actor,road

    def test_complete_mixed_junction_and_ordinary_driving_grid_can_pass(self):
        m,a,road=self.fixture(mixed=True);context=m._road_validation_context
        result=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['contract'],BODY_CONTRACT)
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
        self.assertEqual(result['checked_extent'],[.4,.2])
        self.assertEqual(result['extent_role'],'tracking_effective')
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
        self.assertIsNone(result['planned_query_points'])
        self.assertIsNone(result['planned_grid_points'])
        self.assertFalse(result['planned_grid_materialized'])
        self.assertLess(result['query_requests'],result['materialized_query_points'])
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
        self.assertEqual(effective['checked_extent'],[.4,.2])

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

    def test_initial_tracking_ring_clip_recovers_with_complete_physical_check(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x)>.15)
        getter=m._ego_extent
        result=certify_wrapper(m,self.candidate(),a,(.48,.2))
        self.assertEqual(result['contract'],CONTRACT)
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['mode'],'initial_tracking_margin_recovery')
        self.assertTrue(result['physical']['ok'])
        self.assertEqual(result['physical']['checked_extent'],[.4,.1])
        self.assertEqual(result['physical']['extent_role'],'physical')
        self.assertFalse(result['tracking_effective']['ok'])
        self.assertEqual(result['tracking_effective']['failure']['pose_index'],0)
        self.assertTrue(result['recovery']['eligible'])
        self.assertFalse(result['recovery']['physical_contains_failure_point'])
        self.assertTrue(result['recovery']['tracking_effective_contains_failure_point'])
        self.assertIs(m._ego_extent,getter)

    def test_future_tracking_clip_stays_hard_when_actual_origin_is_clear(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x)>.15 and y>1.)
        result=certify_wrapper(m,self.candidate(),a,(.48,.2))
        self.assertTrue(result['physical']['ok'])
        self.assertTrue(result['tracking_effective']['body_checks'][0]['ok'])
        self.assertGreater(result['tracking_effective']['failure']['pose_index'],0)
        self.assertFalse(result['ok']);self.assertEqual(result['mode'],'rejected')
        self.assertFalse(result['recovery']['eligible'])

    def test_physical_body_clip_and_height_error_cannot_recover(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x)>.05)
        result=certify_wrapper(m,self.candidate(),a,(.48,.2))
        self.assertFalse(result['physical']['ok']);self.assertFalse(result['ok'])
        m,a,_=self.fixture(z=lambda x,y:.6 if abs(x)>.15 else 0.)
        result=certify_wrapper(m,self.candidate(),a,(.48,.2))
        self.assertTrue(result['physical']['ok'])
        self.assertEqual(result['tracking_effective']['reason'],'wrong_driving_surface_elevation')
        self.assertFalse(result['ok']);self.assertFalse(result['recovery']['eligible'])

    def test_recovery_requires_actual_yaw_zero_and_a_true_tracking_ring_point(self):
        m,a,_=self.fixture(hole=lambda x,y:abs(x)>.15)
        result=certify_wrapper(m,self.candidate(),a,(.48,.2))
        import copy
        for mutate in ('nonzero_origin','missing_origin_source','inside_physical','outside_effective','unavailable'):
            effective=copy.deepcopy(result['tracking_effective'])
            if mutate=='nonzero_origin':effective['body_checks'][0]['local_pose'][2]=.01
            elif mutate=='missing_origin_source':effective['body_checks'][0]['sources']=[]
            elif mutate=='inside_physical':effective['failure']['world_xy']=[0.,0.]
            elif mutate=='outside_effective':effective['failure']['world_xy']=[20.,20.]
            else:effective['reason']='driving_surface_unavailable'
            self.assertFalse(_initial_margin_recovery(result['physical'],effective)['eligible'],mutate)

    def test_two_extent_cache_shares_real_points_but_keeps_distinct_bodies(self):
        m,a,_=self.fixture()
        result=certify_wrapper(m,self.candidate(),a,(.48,.2))
        self.assertTrue(result['ok']);self.assertEqual(result['mode'],'effective_complete')
        self.assertGreater(result['tracking_effective']['query_cache_hits'],0)
        self.assertEqual(result['tracking_effective']['body_cache_hits'],0)
        warm=certify_wrapper(m,self.candidate(),a,(.48,.2))
        for core in (warm['physical'],warm['tracking_effective']):
            self.assertTrue(core['ok']);self.assertEqual(core['actual_raw_map_queries'],0)
            self.assertEqual(core['body_cache_hits'],core['poses_planned'])
            self.assertTrue(core['planned_grid_materialized'])
            self.assertEqual(core['planned_query_points'],core['materialized_query_points'])

    def test_lazy_rejection_does_not_build_future_body_grids_and_invalid_extent_fails(self):
        m,a,_=self.fixture(hole=lambda x,y:True)
        with mock.patch('variants.progressive_l2.l2_field.driving_surface._body_grid',wraps=_body_grid) as build:
            core=certify_driving_surface(m,self.candidate(),a,(.4,.2))
        self.assertEqual(build.call_count,1)
        self.assertEqual(core['poses_checked'],1)
        self.assertFalse(core['planned_grid_materialized'])
        self.assertIsNone(core['planned_grid_points'])
        for extent in ((.39,.2),(.4,.09),(float('nan'),.2)):
            wrapper=certify_wrapper(m,self.candidate(),a,extent)
            self.assertFalse(wrapper['ok'])
            self.assertIsNone(wrapper['physical']);self.assertIsNone(wrapper['tracking_effective'])

    def test_archived_p16_step484_world_coordinate_ring_handles_float_roundoff(self):
        # Saved P16 RTV484 origin and first effective-only failure. This
        # exercises metre-scale extents at large world coordinates, where
        # the boundary projection can exceed its intended extent by 2e-15.
        physical=dict(ok=True,checked_extent=[2.4548846310935915,1.0641667617346684])
        effective=dict(reason='outside_driving_surface',checked_extent=[2.5348846310935915,1.1441667617346685],
            failure=dict(pose_index=0,query_index=54,world_xy=[-197.75020370691462,99.17764499988184]),
            body_checks=[dict(local_pose=[0.,0.,0.],sources=['actual_origin_yaw_zero'],
                world_center=[-196.76620483398438,98.5916976928711],
                world_heading=[.5484418303934132,.8361887099660713])])
        recovery=_initial_margin_recovery(physical,effective)
        self.assertTrue(recovery['eligible'])
        self.assertFalse(recovery['physical_contains_failure_point'])
        self.assertTrue(recovery['tracking_effective_contains_failure_point'])
        self.assertAlmostEqual(abs(recovery['point_origin_body_xy'][1]),1.1441667617346685)


class PositiveCacheBatchTests(unittest.TestCase):
    @staticmethod
    def lookup(driving=True,z=0.):
        return dict(driving=driving,waypoint=(dict(lane_id=1) if driving else None),
                    z_error_m=z if driving else None)

    def run_queries(self,queries,initial_cache,options=None,oracle=False,guard_after=None):
        import copy
        m,a,road=SurfaceTests.fixture(self,**(options or {}))
        calls=[];raw=road.get_waypoint
        def observe(location,project_to_road=False):
            calls.append((location.x,location.y,location.z,project_to_road))
            return raw(location,project_to_road)
        road.get_waypoint=observe
        class GuardCache(dict):
            def get(self,key,default=None):
                if guard_after is not None and key==guard_after:
                    raise AssertionError('A point after the first failure was inspected')
                return super().get(key,default)
        cache=GuardCache(copy.deepcopy(initial_cache))
        counter=surface._RawCounter(road);resolver=bypass.LaneFootprintMap(m,counter)
        function=scalar_p20_query_oracle if oracle else surface._check_body_queries
        result=function(m,resolver,counter,cache,np.asarray(queries,dtype=float),0.)
        return result,dict(cache),calls

    def assert_equivalent(self,queries,cache,options=None,guard_after=None):
        old=self.run_queries(queries,cache,options,oracle=True)
        new=self.run_queries(queries,cache,options,guard_after=guard_after)
        self.assertEqual(new,old)
        return new

    def test_all_known_positive_run_bypasses_scalar_lookup_with_identical_counts(self):
        queries=np.column_stack((np.arange(128)*.1,np.zeros(128)))
        cache={tuple(p):self.lookup(z=float(i%5)*.1)for i,p in enumerate(queries)}
        expected=self.run_queries(queries,cache,oracle=True)
        with mock.patch.object(surface,'_lookup',wraps=surface._lookup) as lookup:
            actual=self.run_queries(queries,cache)
        self.assertEqual(actual,expected)
        self.assertEqual(lookup.call_count,0)
        self.assertEqual(actual[0]['query_requests'],128)
        self.assertEqual(actual[0]['query_cache_hits'],128)
        self.assertEqual(actual[0]['maximum_z_error_m'],.4)
        self.assertEqual(actual[2],[])

    def test_mixed_runs_misses_and_repeated_points_keep_raw_order_and_cache_counts(self):
        queries=[[0.,0.],[.1,0.],[.2,0.],[.1,0.],[.3,0.],[.4,0.]]
        result,cache,calls=self.assert_equivalent(queries,
            {(0.,0.):self.lookup(z=.2),(.2,0.):self.lookup(z=.1)})
        self.assertEqual(result['query_cache_hits'],3)
        self.assertEqual(result['resolver_calls'],3)
        self.assertEqual([c[0]for c in calls],[.1,.3,.4])

    def test_cached_negative_stops_before_inspecting_any_later_point(self):
        queries=[[0.,0.],[.1,0.],[.2,0.],[.3,0.]]
        result,cache,calls=self.assert_equivalent(queries,
            {(0.,0.):self.lookup(),(.2,0.):self.lookup(False),(.3,0.):self.lookup()},
            guard_after=(.3,0.))
        self.assertEqual(result['failure']['query_index'],2)
        self.assertEqual(result['query_requests'],3)
        self.assertEqual([c[0]for c in calls],[.1])

    def test_uncached_negative_keeps_scalar_resolver_fallback_and_no_later_query(self):
        queries=[[0.,0.],[.1,0.],[.2,0.],[.3,0.]]
        result,cache,calls=self.assert_equivalent(queries,{(0.,0.):self.lookup()},
            options=dict(hole=lambda x,y:x==.2),guard_after=(.3,0.))
        self.assertEqual(result['failure']['query_index'],2)
        self.assertEqual([c[0]for c in calls],[.1,.2,.2])
        self.assertEqual([c[3]for c in calls],[False,False,True])
        self.assertNotIn((.3,0.),cache)

    def test_cached_wrong_height_includes_failure_height_and_stops_in_original_order(self):
        queries=[[0.,0.],[.1,0.],[.2,0.]]
        result,cache,calls=self.assert_equivalent(queries,
            {(0.,0.):self.lookup(z=.5),(.1,0.):self.lookup(z=.6),(.2,0.):self.lookup()},
            guard_after=(.2,0.))
        self.assertEqual(result['failure']['reason'],'wrong_driving_surface_elevation')
        self.assertEqual(result['maximum_z_error_m'],.6)
        self.assertEqual(result['query_requests'],2)
        self.assertEqual(result['driving_queries'],2)
        self.assertEqual(calls,[])

    def test_nearby_float_bits_and_signed_zero_keep_original_exact_tuple_semantics(self):
        near=float(np.nextafter(.1,1.))
        queries=[[.1,0.],[near,0.],[-0.,0.],[0.,-0.]]
        result,cache,calls=self.assert_equivalent(queries,{(.1,0.):self.lookup()})
        self.assertEqual(result['query_cache_hits'],2)
        self.assertEqual([c[0]for c in calls],[near,-0.])
        self.assertNotEqual(np.float64(.1).tobytes(),np.float64(near).tobytes())
        self.assertIn((near,0.),cache)

    def test_incomplete_positive_cache_value_retains_fail_closed_scalar_behavior(self):
        for function in (scalar_p20_query_oracle,surface._check_body_queries):
            m,a,road=SurfaceTests.fixture(self)
            cache={(0.,0.):self.lookup(z=None)}
            counter=surface._RawCounter(road);resolver=bypass.LaneFootprintMap(m,counter)
            with self.assertRaises(TypeError):function(m,resolver,counter,cache,np.array([[0.,0.]]),0.)
            self.assertEqual(road.calls,0)

    def test_complete_cold_warm_negative_and_two_extent_certificates_equal_scalar_p20(self):
        cases=[dict(mixed=True),dict(hole=lambda x,y:abs(x)>.15),
               dict(hole=lambda x,y:abs(x)>.15 and y>1.),
               dict(hole=lambda x,y:abs(x)>.05),dict(z=.6)]
        for options in cases:
            with self.subTest(options=options):
                old_m,old_a,old_road=SurfaceTests.fixture(self,**options)
                new_m,new_a,new_road=SurfaceTests.fixture(self,**options)
                for candidate in (SurfaceTests.candidate(curve=True),SurfaceTests.candidate(curve=True),
                                  SurfaceTests.candidate(fast=1.5,curve=True)):
                    with mock.patch.object(surface,'_check_body_queries',scalar_p20_query_oracle):
                        old=certify_wrapper(old_m,candidate,old_a,(.48,.2))
                    new=certify_wrapper(new_m,candidate,new_a,(.48,.2))
                    self.assertEqual(new,old)
                    self.assertEqual(new_road.calls,old_road.calls)
                    self.assertEqual(new_m._progressive_driving_surface_cache[1],
                                     old_m._progressive_driving_surface_cache[1])


if __name__=='__main__':unittest.main()
