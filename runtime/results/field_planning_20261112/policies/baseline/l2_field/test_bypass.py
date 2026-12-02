"""Regression for CARLA returning no lane at an otherwise covered permitted seam."""
import unittest
from types import SimpleNamespace as NS
from .bypass import LaneFootprintMap


class RoadLookupTests(unittest.TestCase):
    def setUp(self):
        transform=NS(location=NS(x=-3.5,y=0.),
                     get_right_vector=lambda:NS(x=1.,y=0.),
                     get_forward_vector=lambda:NS(x=0.,y=1.))
        self.neighbour=NS(transform=transform,lane_width=3.5)
        self.near=NS(get_left_lane=lambda:self.neighbour,get_right_lane=lambda:None)
        self.manager=NS(_lane_type_is_driving=lambda wp:True,
                        _lane_boundary_allows=lambda wp,side:(side=='left',{}),
                        _adjacent_lane_valid=lambda wp,target,side:(target is not None,'',{}))
        self.map=NS(get_waypoint=lambda loc,project_to_road:self.near if project_to_road else None)

    def test_known_neighbour_footprint_resolves_null_seam(self):
        found=LaneFootprintMap(self.manager,self.map).get_waypoint(NS(x=-1.754,y=0.))
        self.assertIs(found,self.neighbour)

    def test_solid_or_opposing_lane_is_rejected(self):
        for allowed,valid in [(False,True),(True,False)]:
            self.manager._lane_boundary_allows=lambda *a:(allowed,{})
            self.manager._adjacent_lane_valid=lambda *a:(valid,'',{})
            self.assertIsNone(LaneFootprintMap(self.manager,self.map).get_waypoint(NS(x=-1.754,y=0.)))

    def test_nearest_lane_cannot_authorize_uncovered_points(self):
        for loc in [NS(x=-5.3,y=0.),NS(x=-1.6,y=0.),NS(x=-2.,y=1.)]:
            self.assertIsNone(LaneFootprintMap(self.manager,self.map).get_waypoint(loc))
