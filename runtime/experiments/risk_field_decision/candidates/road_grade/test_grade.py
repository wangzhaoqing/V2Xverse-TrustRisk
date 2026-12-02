import unittest
from types import SimpleNamespace as NS
import numpy as np
from road_grade import LaneGrade


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.anchor=NS(road_id=11,section_id=0,lane_id=-2)
        self.grade=LaneGrade(self.anchor,[(0.,0.,0.,0.),(10.,10.,0.,-1.0),(20.,20.,0.,-2.0)],.03,.03)
        self.query=NS(road_id=11,section_id=0,lane_id=-1,s=12.,is_junction=False)

    def test_mid_grade_with_independent_anchor(self):
        self.assertAlmostEqual(self.grade.expected(self.query,(12.,3.5)),-1.17)
        # A different deck still fails when measured against this independent estimate.
        self.assertGreater(abs(self.grade.expected(self.query,(12.,3.5))-5.),.5)

    def test_no_transfer_between_distinct_roads(self):
        self.query.road_id=12
        self.assertEqual(self.grade.expected(self.query,(12.,3.5)),.03)

    def test_reject_ambiguous_geometry(self):
        for key,value in [('section_id',1),('lane_id',2),('lane_id',-4),('is_junction',True),('s',35.)]:
            query=NS(**vars(self.query));setattr(query,key,value)
            self.assertEqual(self.grade.expected(query,(12.,3.5)),.03)
        self.assertEqual(self.grade.expected(self.query,(12.,10.)),.03)

    def test_foreign_deck_at_ego_elevation_still_rejected_on_slope(self):
        p=(12.,3.5)
        self.query.road_id=43
        # Old flat Z alone would accept this other deck at z=0.
        self.assertGreater(abs(self.grade.checked_reference(self.query,p,0.)),.5)
        a=self.grade.checked_array((43,0,-1),np.array([12.]),np.array([p]),np.array([0.]))
        self.assertGreater(abs(a[0]),.5)
        self.assertEqual(self.grade.checked_reference(self.query,p,8.),.03)

    def test_unbound_elevation_abstains_outside_supported_xy(self):
        self.query.road_id=43
        for pt in [(12.,20.),(-10.,0.),(30.,0.)]:
            self.assertEqual(self.grade.checked_reference(self.query,pt,0.),.03)

    def test_scalar_and_vector_agree(self):
        stations=np.array([-1.,0.,3.,10.,12.,19.,20.,21.])
        points=np.column_stack((stations,np.zeros(len(stations))))
        points[3,1]=12.
        expected=[]
        for s,pt in zip(stations,points):
            self.query.s=s
            expected.append(self.grade.expected(self.query,pt))
        np.testing.assert_allclose(expected,self.grade.expected_array((11,0,-1),stations,points))


if __name__=='__main__':unittest.main()
