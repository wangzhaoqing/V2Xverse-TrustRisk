"""Narrow unmarked-junction exceptions retain all later native hard checks."""
import inspect
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from team_code.trustrisk.road_policy import validate_road as native_validate
from team_code.trustrisk import multilevel_decision as native
from variants.progressive_l2.l2_field import bypass,junction_road
from variants.progressive_l2.l2_field.junction_road import validate_road,CONTRACT


class Transform:
    def __init__(self,x=0.,y=0.,z=0.):self.location=NS(x=x,y=y,z=z)
    def get_forward_vector(self):return NS(x=1.,y=0.,z=0.)
    def get_right_vector(self):return NS(x=0.,y=1.,z=0.)


class Map:
    def __init__(self,junction=True,other=False,hole=False,marking='none',transition=False,hidden_solid=False,unknown_mark=False):
        self.junction=junction;self.other=other;self.hole=hole
        self.marking=marking;self.transition=transition
        self.hidden_solid=hidden_solid;self.unknown_mark=unknown_mark

    def get_waypoint(self,location,project_to_road=False):
        x,y=location.x,location.y
        if self.hole and x<0. and y<-.9:return None
        lane=1 if (x<1. if self.transition else y>=0.) else 2
        middle=(.9+.04*max(x,0.))*(1. if lane==1 else -1.)
        jid=563 if self.other and y<0. else 562
        wp=NS(road_id=607 if self.transition else (607 if lane==2 else 706),section_id=0,
            lane_id=lane,lane_width=3.5,lane_type='Driving',is_junction=self.junction,
            transform=Transform(x,middle),left_lane_marking=NS(type=self.marking),
            right_lane_marking=NS(type=self.marking))
        wp.get_junction=lambda:NS(id=jid)
        if self.hidden_solid and y<0.:wp.left_lane_marking=NS(type='solid')
        if self.unknown_mark and y<0.:wp.left_lane_marking=None
        wp.get_left_lane=lambda:None;wp.get_right_lane=lambda:None
        return wp


class JunctionRoadTests(unittest.TestCase):
    @staticmethod
    def known_wrapper():
        # Construct the actual adapter installed by --adaptive-bypass, without
        # constructing a CARLA Client, actor, map, or simulation loop.
        module=NS(**vars(native))
        manager=native.MultiLevelDecisionManager({'mode':'perception'})
        bypass.install(NS(step=0),manager,module)
        return module.validate_road

    def fixture(self,**map_options):
        road=Map(**map_options);pose=Transform()
        manager=NS(_road_validation_context=(road,pose),_current_timestamp=1.,
            _ego_extent=lambda:(1.,1.),
            _local_to_world=lambda p,t:np.asarray(p)[:,[1,0]],
            _make_carla_location=lambda x,y,z:NS(x=x,y=y,z=z),
            _lane_type_is_driving=lambda wp:wp is not None and wp.lane_type=='Driving',
            _lane_key=lambda wp:(wp.road_id,wp.section_id,wp.lane_id),
            _lane_boundary_allows=lambda wp,side:(False,dict(type=road.marking,lane_change='none',reason='test_none_boundary')),
            _adjacent_lane_valid=lambda *args:(False,'missing',None))
        actor=NS(get_transform=lambda:pose,get_world=lambda:NS(get_map=lambda:road))
        points=np.array([[0.,1.],[0.,2.],[0.,3.]])
        reference=np.array([[0.,.2],[0.,8.]])
        return manager,actor,points,reference

    def run_model(self,**options):
        m,a,p,r=self.fixture(**options)
        return validate_road(m,p,a,r),native_validate(m,p,a)

    def test_unmarked_same_junction_union_can_pass_while_original_false_is_unchanged(self):
        m,a,p,r=self.fixture();before=native_validate(m,p,a)
        source=inspect.getsource(native_validate)
        result=validate_road(m,p,a,r)
        self.assertFalse(before['ok'])
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['contract'],CONTRACT)
        self.assertGreater(result['junction_union']['accepted_boundary_overrides'],0)
        self.assertEqual(source,inspect.getsource(native_validate))
        self.assertEqual(before,native_validate(m,p,a))
        for body in result['junction_union']['body_checks']:
            if not body['accepted']:continue
            self.assertEqual(body['same_junction_points'],body['grid_points'])
            self.assertEqual(body['driving_points'],body['grid_points'])
            self.assertLessEqual(body['grid_spacing_max_m'],.1+1e-12)
            self.assertEqual(body['body_pose']['half_width_m'],1.05)
            self.assertEqual(len(body['grid_sha256']),64)

    def test_real_solid_and_curb_boundaries_remain_hard(self):
        for marking in ('solid','solid_broken','curb'):
            result,old=self.run_model(marking=marking)
            self.assertFalse(result['ok']);self.assertFalse(old['ok'])
            self.assertEqual(result['junction_union']['accepted_boundary_overrides'],0)

    def test_nonjunction_and_other_junction_coverage_are_not_authorized(self):
        for options in (dict(junction=False),dict(other=True)):
            result,old=self.run_model(**options)
            self.assertFalse(result['ok']);self.assertFalse(old['ok'])
            self.assertEqual(result['junction_union']['accepted_boundary_overrides'],0)

    def test_body_grid_hole_is_rejected_even_if_native_body_stations_miss_it(self):
        result,_=self.run_model(hole=True)
        self.assertFalse(result['ok'])
        self.assertTrue(any(r.get('reason')=='body_leaves_driving_surface_union'
            for r in result['junction_union']['body_checks']))

    def test_public_corridor_lateral_error_and_direction_remain_hard(self):
        m,a,p,r=self.fixture()
        for reference in (r+[5.,0.],r[::-1]):
            result=validate_road(m,p,a,reference)
            self.assertFalse(result['ok'])
            self.assertEqual(result['junction_union']['accepted_boundary_overrides'],0)

    def test_centre_transition_exception_continues_body_and_later_checks(self):
        m,a,p,r=self.fixture(transition=True)
        result=validate_road(m,p,a,r)
        self.assertTrue(result['ok'],result)
        causes={x['cause'] for x in result['junction_union']['overrides']}
        self.assertIn('centre_lane_transition',causes)
        self.assertIn('body_boundary',causes)

    def test_successful_first_exception_does_not_skip_a_later_wrong_way_segment(self):
        m,a,_,r=self.fixture()
        path=np.array([[0.,1.],[0.,2.],[0.,1.],[0.,3.]])
        result=validate_road(m,path,a,r)
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'],'opposes_lane_direction')
        self.assertGreater(result['junction_union']['accepted_boundary_overrides'],0)

    def test_wrong_elevation_unknown_marking_and_unpinned_source_fail_closed(self):
        m,a,p,r=self.fixture()
        m._road_validation_context[1].location.z=2.
        result=validate_road(m,p,a,r)
        self.assertFalse(result['ok'])
        def different_native(manager,points,actor):return {'ok':True}
        self.assertFalse(validate_road(m,p,a,r,native_validate=different_native)['ok'])
        self.assertFalse(validate_road(m,p,None,r)['ok'])

    def test_none_causal_edge_does_not_authorize_another_explicit_body_marking(self):
        for options in (dict(hidden_solid=True),dict(unknown_mark=True)):
            result,_=self.run_model(**options)
            self.assertFalse(result['ok'])
            self.assertEqual(result['junction_union']['accepted_boundary_overrides'],0)

    def test_missing_causal_type_is_unknown_not_literal_none_marking(self):
        m,a,p,r=self.fixture()
        m._lane_boundary_allows=lambda *args:(False,dict(lane_change='none'))
        result=validate_road(m,p,a,r)
        self.assertFalse(result['ok'])
        self.assertEqual(result['junction_union']['accepted_boundary_overrides'],0)

    def test_cache_is_scoped_to_pose_reference_extent_and_timestamp(self):
        m,a,p,r=self.fixture()
        first=validate_road(m,p,a,r)
        first_map=m._junction_surface_body_cache[0][0]
        second=validate_road(m,p,a,r)
        second_map=m._junction_surface_body_cache[0][0]
        self.assertTrue(first['ok'] and second['ok'])
        self.assertGreater(second['junction_union']['body_cache_hits'],0)
        # Each call owns a fresh wrapper. Cache reuse inside one map is safe;
        # an integer-id coincidence must not reuse a prior wrapper's queries.
        self.assertIsNot(first_map,second_map)
        self.assertIs(first_map.road_map,second_map.road_map)
        self.assertEqual(second['junction_union']['actual_map_queries_this_call'],first['junction_union']['actual_map_queries_this_call'])
        rejected=validate_road(m,p,a,r+[5.,0.])
        self.assertFalse(rejected['ok'])

    def test_raw_adapter_metadata_and_known_wrapper_preserve_original_false(self):
        m,a,p,r=self.fixture()
        wrapper=self.known_wrapper()
        context=m._road_validation_context
        before=wrapper(m,p,a)
        result=validate_road(m,p,a,r,native_validate=wrapper)
        self.assertFalse(before['ok'])
        self.assertTrue(result['ok'],result)
        self.assertIs(m._road_validation_context,context)
        self.assertEqual(before,wrapper(m,p,a))
        adapter=result['native_adapter']
        self.assertEqual(adapter['kind'],'adaptive_bypass_lane_footprint')
        self.assertEqual(adapter['contract'],junction_road.NATIVE_ADAPTER_CONTRACT)
        self.assertEqual(adapter['wrapper_source_sha256'],hashlib.sha256(inspect.getsource(wrapper).encode()).hexdigest())
        self.assertEqual(adapter['lane_footprint_map_source_sha256'],hashlib.sha256(inspect.getsource(bypass.LaneFootprintMap).encode()).hexdigest())
        self.assertTrue(adapter['wrapper_closed_over_native'])
        self.assertTrue(adapter['runtime_code_identity_checked'])
        self.assertTrue(adapter['guard_map_is_validator_map'])
        self.assertTrue(adapter['context_restored'])
        raw=validate_road(m,p,a,r)
        self.assertEqual(raw['native_adapter']['contract'],'pinned_native_road_adapter_v2')
        self.assertEqual(raw['native_adapter']['kind'],'progressive_lane_footprint')
        self.assertIsNone(raw['native_adapter']['wrapper_source_sha256'])
        self.assertEqual(raw['native_adapter']['lane_footprint_map_source_sha256'],junction_road.LANE_FOOTPRINT_MAP_SOURCE_SHA256)
        self.assertIsNone(raw['native_adapter']['wrapper_closed_over_native'])
        self.assertEqual(raw['native_adapter']['map_context_kind'],'LaneFootprintMap')

    def test_guard_uses_same_permitted_neighbour_map_as_derived_validator(self):
        class FootprintHoleMap(Map):
            def get_waypoint(self,location,project_to_road=False):
                if location.x<0. and location.y<-.9:
                    if not project_to_road:return None
                    near=super().get_waypoint(location,project_to_road)
                    neighbour=super().get_waypoint(location,project_to_road)
                    near.road_id=123
                    near.get_left_lane=lambda:neighbour
                    return near
                return super().get_waypoint(location,project_to_road)
        m,a,p,r=self.fixture()
        road=FootprintHoleMap()
        m._road_validation_context=(road,m._road_validation_context[1])
        m._lane_boundary_allows=lambda wp,side:(wp.road_id==123,
            dict(type='broken' if wp.road_id==123 else 'none',lane_change='both' if wp.road_id==123 else 'none'))
        m._adjacent_lane_valid=lambda wp,target,side:(wp.road_id==123 and target is not None,'test',None)
        original=native_validate(m,p,a)
        self.assertFalse(original['ok'])
        wrapper=self.known_wrapper()
        for input_validator,kind in [(native_validate,'progressive_lane_footprint'),
                                     (wrapper,'adaptive_bypass_lane_footprint')]:
            with mock.patch.object(junction_road._Guard,'_lookup',autospec=True,
                    side_effect=junction_road._Guard._lookup) as lookup:
                result=validate_road(m,p,a,r,native_validate=input_validator)
            self.assertTrue(result['ok'],result)
            self.assertGreater(lookup.call_count,0)
            self.assertTrue(all(type(call[0][0].road_map) is bypass.LaneFootprintMap for call in lookup.call_args_list))
            self.assertTrue(all(call[0][0].road_map.road_map is road for call in lookup.call_args_list))
            self.assertEqual(result['native_adapter']['kind'],kind)
            self.assertTrue(result['native_adapter']['guard_map_is_validator_map'])
            self.assertIs(m._road_validation_context[0],road)
            self.assertEqual(original,native_validate(m,p,a))
        hole=NS(x=-.5,y=-1.,z=0.)
        m._lane_boundary_allows=lambda wp,side:(False,dict(type='solid',lane_change='none'))
        self.assertIsNone(bypass.LaneFootprintMap(m,road).get_waypoint(hole,project_to_road=False))
        self.assertFalse(validate_road(m,p,a,r)['ok'])

    def test_known_wrapper_restores_context_after_failure_and_missing_reference(self):
        m,a,p,r=self.fixture(marking='solid')
        wrapper=self.known_wrapper();context=m._road_validation_context
        for reference in (r,None):
            result=validate_road(m,p,a,reference,native_validate=wrapper)
            self.assertFalse(result['ok'])
            self.assertIs(m._road_validation_context,context)
            self.assertTrue(result['native_adapter']['context_restored'])
        del m._road_validation_context
        result=validate_road(m,p,a,r,native_validate=wrapper)
        self.assertFalse(result['ok'])
        self.assertIs(m._road_validation_context[0],a.get_world().get_map())
        self.assertNotIsInstance(m._road_validation_context[0],bypass.LaneFootprintMap)

    def test_wrapper_unknown_closed_validator_or_map_class_fail_closed(self):
        m,a,p,r=self.fixture();wrapper=self.known_wrapper()
        def unknown(owner,points,ego):return dict(ok=True)
        # Same known wrapper code cannot authorize an unknown closure.
        import types
        cell=(lambda value:lambda:value)(unknown).__closure__[0]
        changed=types.FunctionType(wrapper.__code__,wrapper.__globals__,wrapper.__name__,None,(cell,))
        result=validate_road(m,p,a,r,native_validate=changed)
        self.assertFalse(result['ok']);self.assertIn('source identity mismatch',result['detail'])
        class FakeMap:
            def __init__(self,*args):pass
            def get_waypoint(self,*args,**kwargs):return None
        with mock.patch.object(bypass,'LaneFootprintMap',FakeMap):
            for input_validator in (wrapper,native_validate):
                result=validate_road(m,p,a,r,native_validate=input_validator)
                self.assertFalse(result['ok']);self.assertIn('source identity mismatch',result['detail'])

    def test_warm_cache_avoids_source_inspection_and_detects_runtime_mutation(self):
        m,a,p,r=self.fixture();wrapper=self.known_wrapper()
        self.assertTrue(validate_road(m,p,a,r,native_validate=wrapper)['ok'])
        self.assertTrue(validate_road(m,p,a,r,native_validate=native_validate)['ok'])
        with mock.patch.object(junction_road.inspect,'getsource',side_effect=AssertionError('warm cache inspected source')):
            self.assertTrue(validate_road(m,p,a,r,native_validate=wrapper)['ok'])
            self.assertTrue(validate_road(m,p,a,r,native_validate=native_validate)['ok'])
        original=bypass.LaneFootprintMap.get_waypoint
        def changed(self,location,project_to_road=False):return None
        with mock.patch.object(bypass.LaneFootprintMap,'get_waypoint',changed):
            for input_validator in (wrapper,native_validate):
                result=validate_road(m,p,a,r,native_validate=input_validator)
                self.assertFalse(result['ok']);self.assertIn('runtime method identity mismatch',result['detail'])
        self.assertIs(bypass.LaneFootprintMap.get_waypoint,original)
        self.assertTrue(validate_road(m,p,a,r,native_validate=wrapper)['ok'])
        with mock.patch.object(bypass.LaneFootprintMap.get_waypoint,'__defaults__',(True,)):
            for input_validator in (wrapper,native_validate):
                result=validate_road(m,p,a,r,native_validate=input_validator)
                self.assertFalse(result['ok']);self.assertIn('runtime method identity mismatch',result['detail'])


if __name__=='__main__':unittest.main()
