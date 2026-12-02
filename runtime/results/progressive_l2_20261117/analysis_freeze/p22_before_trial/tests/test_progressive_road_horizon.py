"""The complete reachable spatial arc, not sparse chords or remote support."""
from types import SimpleNamespace as NS
import unittest
import numpy as np
from variants.progressive_l2.l2_field.road_horizon import execution_road_prefix,array_sha256


def candidate(geometry,nominal,slow=None,fast=None):
    nominal=np.asarray(nominal,dtype=float)
    return NS(path=NS(points=np.asarray(geometry,dtype=float)),waypoints=nominal,
              execution_bounds=[nominal.copy() if slow is None else np.asarray(slow,dtype=float),
                                nominal.copy() if fast is None else np.asarray(fast,dtype=float)])


class RoadHorizonTests(unittest.TestCase):
    def straight(self):
        geometry=np.column_stack((np.zeros(141),np.linspace(0.,28.,141)))
        p=np.column_stack((np.zeros(10),np.linspace(.15,1.5,10)))
        fast=np.column_stack((np.zeros(10),np.linspace(.35,3.5,10)))
        return candidate(geometry,p,fast=fast)

    def test_remote_support_is_excluded_but_exact_reachable_endpoint_retained(self):
        c=self.straight();prefix,proof=execution_road_prefix(c)
        np.testing.assert_allclose(prefix[-1],[0.,3.5])
        self.assertEqual(proof['horizon_s'],2.)
        self.assertAlmostEqual(proof['maximum_progress_m'],3.5)
        self.assertAlmostEqual(proof['remote_support_m'],24.5)
        self.assertTrue(np.all(prefix[:,1]<=3.5))
        expected=c.path.points[(c.path.points[:,1]>0.)&(c.path.points[:,1]<3.5)]
        for p in expected:self.assertTrue(np.any(np.all(prefix==p,axis=1)))

    def test_complete_curved_arc_is_retained_when_clock_knots_skip_a_corner(self):
        geometry=[[0.,1.],[1.,1.],[1.,2.],[2.,2.]]
        clock=np.zeros((10,2));clock[-1]=[1.,1.6]
        prefix,proof=execution_road_prefix(candidate(geometry,clock))
        np.testing.assert_allclose(prefix,[[0.,0.],[0.,1.],[1.,1.],[1.,1.6]])
        self.assertAlmostEqual(proof['maximum_progress_m'],2.6)
        # An obstacle at this bend would be missed by the single sparse
        # origin-to-end chord; the required road prefix keeps the bend.
        self.assertTrue(np.any(np.all(prefix==[1.,1.],axis=1)))

    def test_farthest_nominal_or_slow_knot_is_not_assumed_to_be_fast_endpoint(self):
        c=self.straight();c.waypoints[-1]=[0.,4.1];c.execution_bounds[0][-1]=[0.,4.3]
        prefix,proof=execution_road_prefix(c)
        self.assertAlmostEqual(proof['maximum_progress_m'],4.3)
        np.testing.assert_allclose(prefix[-1],[0.,4.3])

    def test_arrays_are_not_modified_and_hashes_bind_every_source(self):
        c=self.straight();old=[c.path.points.copy(),c.waypoints.copy()]+[p.copy() for p in c.execution_bounds]
        _,proof=execution_road_prefix(c)
        for name,current,original in zip(('geometry','nominal','slow','fast'),
                [c.path.points,c.waypoints]+c.execution_bounds,old):
            np.testing.assert_array_equal(current,original)
            self.assertEqual(proof['input_sha256'][name],array_sha256(original))
        c.execution_bounds[1][-1,1]+=.01
        _,changed=execution_road_prefix(c)
        self.assertNotEqual(proof['input_sha256']['fast'],changed['input_sha256']['fast'])

    def test_submillimeter_projection_error_is_recorded_not_hidden(self):
        c=self.straight();c.waypoints[-1,0]=.001
        prefix,proof=execution_road_prefix(c)
        self.assertAlmostEqual(proof['projection_residual_m']['nominal'],.001)
        self.assertTrue(proof['requires_separate_clocked_path_road_checks'])
        self.assertEqual(prefix[-1,0],0.)

    def test_unreachable_or_reversing_clock_paths_are_rejected(self):
        for mode in ('unsupported','reverse','short','missing_bound','bad_geometry'):
            c=self.straight()
            if mode=='unsupported':c.waypoints[-1,0]=.01
            elif mode=='reverse':c.execution_bounds[0][5,1]=.01
            elif mode=='short':c.execution_bounds[1]=c.execution_bounds[1][:-1]
            elif mode=='missing_bound':c.execution_bounds=c.execution_bounds[:1]
            else:c.path.points[-1,0]=float('nan')
            with self.assertRaises(ValueError):execution_road_prefix(c)
        with self.assertRaises(ValueError):execution_road_prefix(self.straight(),dt=.1)

    def test_stationary_execution_retains_exact_origin_only(self):
        c=self.straight();c.waypoints[:]=0.;c.execution_bounds=[c.waypoints.copy(),c.waypoints.copy()]
        prefix,proof=execution_road_prefix(c)
        np.testing.assert_array_equal(prefix,[[0.,0.]])
        self.assertEqual(proof['maximum_progress_m'],0.)
        self.assertEqual(proof['road_points_sha256'],array_sha256(prefix))

    def test_canonical_hash_is_shape_and_numeric_value_bound(self):
        p=np.array([[0.,1.],[2.,3.]],dtype=np.float32)
        self.assertEqual(array_sha256(p),array_sha256(p.astype(np.float64)))
        self.assertNotEqual(array_sha256(p),array_sha256(p.reshape(1,4)))


if __name__=='__main__':unittest.main()
