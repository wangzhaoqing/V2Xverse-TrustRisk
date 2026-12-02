"""Conservative measured-box geometry, including the real P10 thin target."""
import copy
import json
import math
from types import SimpleNamespace as NS
import unittest

import numpy as np

from variants.progressive_l2.l2_field.field import (
    oriented_extent, _oriented_measurement, assemble, MEASURED_HALF_EXTENT_FLOOR_M)


# P10 RTV_Q08/C0 step460 fused track6, from the unchanged tracker polygon
# under the actual own transform and original +dt CV forecast. This portable
# fixture contains no privileged target state or rewritten detector values.
THIN_TRACK = json.loads(r'''{"polygon":[[-3.9054923057556152,13.242535591125488],[-3.867358684539795,13.276325225830078],[-3.1998019218444824,12.522897720336914],[-3.237936019897461,12.48910903930664]],"current":[-3.552917718887329,12.88296890258789],"forecast":[[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789],[-3.552917718887329,12.88296890258789]],"sigma":[0.7300000190734863,0.7599999904632568,0.7899999618530273,0.8199999928474426,0.8500000238418579,0.8799999952316284,0.9099999666213989,0.9399999976158142,0.9700000286102295,1],"confidence":0.19044696688652038,"label":0}''')


def corners(extent,yaw,center=(0.,0.)):
    forward=np.array([math.sin(yaw),math.cos(yaw)])
    right=np.array([math.cos(yaw),-math.sin(yaw)])
    return np.array([np.asarray(center)+a*extent[0]*forward+b*extent[1]*right
                     for a,b in ((-1,-1),(-1,1),(1,1),(1,-1))])


class ProgressiveFieldTests(unittest.TestCase):
    def assert_enclosed(self,polygon,extent,yaw,center=None):
        polygon=np.asarray(polygon,dtype=float)
        anchor=polygon.mean(axis=0) if center is None else np.asarray(center,dtype=float)
        forward=np.array([math.sin(yaw),math.cos(yaw)])
        right=np.array([math.cos(yaw),-math.sin(yaw)])
        projected=np.column_stack(((polygon-anchor).dot(forward),(polygon-anchor).dot(right)))
        self.assertTrue(np.all(np.abs(projected)<=np.asarray(extent)+1e-10),projected)

    def test_real_finite_thin_track_is_retained_with_upward_floor_and_raw_metadata(self):
        original=copy.deepcopy(THIN_TRACK)
        extent,yaw,proof=_oriented_measurement(THIN_TRACK['polygon'])
        self.assert_enclosed(THIN_TRACK['polygon'],extent,yaw)
        self.assertAlmostEqual(extent[1],.04)
        self.assertLess(proof['raw_min_half_extent_m'],.03)
        self.assertTrue(proof['floor_applied'])
        self.assertEqual(proof['anchor'],'measured_shape_centroid')
        np.testing.assert_allclose(proof['anchor_xy'],np.mean(THIN_TRACK['polygon'],axis=0))
        self.assertTrue(np.all(np.asarray(extent)>=proof['raw_half_extent_m']))
        self.assertEqual(THIN_TRACK,original)

    def test_rotated_rectangles_and_squares_enclose_all_corners_with_matching_yaw(self):
        for shape in ((2.,.3),(.4,.4),(.5,.499),(.5,.0001)):
            for angle in np.linspace(-math.pi,math.pi,17):
                polygon=corners(shape,angle,center=(23.,-10.))
                extent,yaw=oriented_extent(polygon)
                self.assert_enclosed(polygon,extent,yaw)
                self.assertTrue(all(value>=MEASURED_HALF_EXTENT_FLOOR_M for value in extent))

    def test_asymmetric_skew_requires_maximum_projection_instead_of_half_range(self):
        polygon=np.array([[-1.,-.2],[1.1,-.3],[1.,.5],[-.9,.3]])
        center=polygon.mean(axis=0)
        extent,yaw,proof=_oriented_measurement(polygon)
        self.assert_enclosed(polygon,extent,yaw)
        _,axes=np.linalg.eigh((polygon-center).T.dot(polygon-center))
        old_half_ranges=.5*np.ptp((polygon-center).dot(axes),axis=0)
        maximum=np.max(np.abs((polygon-center).dot(axes)),axis=0)
        self.assertGreater(float(np.max(maximum-old_half_ranges)),.005)
        self.assertFalse(proof['floor_applied'])

    def test_measured_shape_translates_with_forecast_without_a_historical_tail(self):
        polygon=corners((.5,.3),.2,center=(10.,10.))
        future_center=np.array([11.4,9.6])
        extent,yaw,proof=_oriented_measurement(polygon)
        translated=polygon+future_center-polygon.mean(axis=0)
        self.assert_enclosed(translated,extent,yaw,future_center)
        np.testing.assert_allclose(sorted(extent),[.3,.5],atol=1e-12)
        expected_axis=int(np.argmax(proof['pca_axis_projection_ranges_m']))
        self.assertEqual(proof['length_axis_index'],expected_axis)

    def test_near_square_skew_uses_projection_range_order_and_the_same_yaw_axis(self):
        polygon=np.array([[-.9639778689238613,-.8139382898481122],
            [1.1525795449682497,-1.1253633820330622],
            [1.1602571454712838,1.1780846922713786],[-1.0480896825325154,.8386691202755647]])
        extent,yaw,proof=_oriented_measurement(polygon)
        self.assertGreater(proof['pca_axis_projection_ranges_m'][0],proof['pca_axis_projection_ranges_m'][1])
        self.assertEqual(proof['length_axis_index'],0)
        centered=polygon-polygon.mean(axis=0)
        _,axes=np.linalg.eigh(centered.T.dot(centered))
        forward=np.array([math.sin(yaw),math.cos(yaw)])
        self.assertAlmostEqual(abs(float(np.dot(forward,axes[:,0]))),1.,places=12)
        self.assert_enclosed(polygon,extent,yaw)

    def test_invalid_nonfinite_degenerate_and_oversized_observations_fail_closed(self):
        cases=[np.zeros((4,2)),np.array([[0.,0.],[1.,1.],[2.,2.],[3.,3.]]),
               np.array([[0.,0.],[1.,0.],[1.,float('nan')],[0.,1.]]),corners((15.,.3),0.),
               np.full((4,3),1.)]
        for polygon in cases:
            with self.subTest(polygon=polygon):
                with self.assertRaises(ValueError):oriented_extent(polygon)

    def test_assemble_keeps_original_forecasts_and_both_single_source_modes(self):
        pred=NS(track_id=6,label=THIN_TRACK['label'],positions=np.array(THIN_TRACK['forecast']),
            sigma=np.array(THIN_TRACK['sigma']),source='perception_cv',age=0.,
            metadata={},confidence=THIN_TRACK['confidence'])
        modes=[dict(source=source,track=i,label=0,xy=[float(i),8.],velocity=[0.,0.],
                    box=[1.,.5],radius=1.2,sigma=.5,growth=.2,heading=0.,confidence=.8,
                    age=0.,object=source+'/'+str(i),hits=2)
               for i,source in enumerate(('ego','rsu'),1)]
        modes_before=copy.deepcopy(modes);polygon=np.array(THIN_TRACK['polygon'])
        actor=NS(get_transform=lambda:object())
        manager=NS(_current_timestamp=1.,_current_ego_speed=1.,_current_ego_actor=actor,
            _physical_predictions=[pred],_prediction_positions=lambda p:p.positions,
            _current_position=lambda *args:(THIN_TRACK['current'],{}),
            _extent=lambda p:([2.4,1.],0.),_world_to_local=lambda p,tf:p,
            _dynamic_stop_distance=lambda speed:3.)
        streams=NS(origin=np.zeros(2),yaw=0.,cloud=NS(for_ego=lambda *a:NS(modes=modes)))
        tracker=NS(_tracks={6:NS(world_polygon=polygon)})
        field=assemble(manager,streams,np.array([[0.,1.],[0.,20.]]),.2,10,0.,tracker)
        self.assertEqual([(r['source'],r['id']) for r in field.tracks],[('fused',6),('ego',1),('rsu',2)])
        fused=field.tracks[0]
        np.testing.assert_array_equal(fused['xy'][1:],pred.positions)
        np.testing.assert_array_equal(fused['sigma'],np.r_[pred.sigma[0],pred.sigma])
        self.assertEqual(fused['confidence'],pred.confidence)
        self.assertEqual(fused['label'],pred.label)
        self.assertTrue(fused['measured_geometry']['floor_applied'])
        translation=np.array(fused['xy'][0])-polygon.mean(axis=0)
        self.assertEqual(fused['measured_geometry']['placement'],'translated_with_existing_prediction')
        np.testing.assert_allclose(fused['measured_geometry']['shape_translation_xy'],translation)
        self.assert_enclosed(polygon+translation,fused['extent'],fused['yaw'],fused['xy'][0])
        self.assertEqual(modes,modes_before)


if __name__=='__main__':unittest.main()
