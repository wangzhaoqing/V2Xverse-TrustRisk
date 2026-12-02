"""Own-pose tracking budgets use the executed decision clock and footprint."""
import math
import json
import unittest

import numpy as np

from variants.progressive_l2.l2_field.tracking import (
    TrackingEnvelope, BOOTSTRAP_BOUND_M, BOOTSTRAP_CALIBRATION,
    _tube, _corners, _outside_distance)


def previous(now=1.,yaw=0.,position=(0.,0.)):
    xy=np.column_stack((np.zeros(10),np.arange(1,11)*.2))
    return dict(now=now,pose=dict(x=position[0],y=position[1],yaw=yaw),
        xy=xy.tolist(),execution_bounds=[xy.tolist(),xy.tolist()],
        geometry=np.column_stack((np.zeros(21),np.arange(21)*.1)).tolist(),
        physical_extent=[2.45,1.06],source='L2_selected',step=20,frame=900,dt=.2)


def actual_local(right,forward,yaw=0.,origin_yaw=0.,origin=(0.,0.)):
    a=math.radians(origin_yaw)
    x=origin[0]-math.sin(a)*right+math.cos(a)*forward
    y=origin[1]+math.cos(a)*right+math.sin(a)*forward
    return dict(x=x,y=y,yaw=origin_yaw+yaw)


# Own-vehicle-only development fixture extracted from the archived P9 raw
# perception pose, actual 50 ms body snapshots and held-steer emergency path.
# It is portable test data; the hashed full raw sources remain in the separate
# calibration receipt. No target/scene actor is an input to this calibration.
RTV_FIRST_BRAKE = json.loads(r'''{"previous":{"xy":[[0.019001081585884094,0.6458867788314819],[0.06711321324110031,1.1899298429489136],[0.11199142038822174,1.5330510139465332],[0.1334017664194107,1.6776407957077026],[0.13418225944042206,1.6829116344451904],[0.13418225944042206,1.6829116344451904],[0.13418225944042206,1.6829116344451904],[0.13418225944042206,1.6829116344451904],[0.13418225944042206,1.6829116344451904],[0.13418225944042206,1.6829116344451904]],"execution_bounds":[[[0.011352290809963635,0.38599946604563506],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907],[0.011802239417430372,0.4012985739646907]],[[0.019001081683083246,0.6458867730677099],[0.07372000704359222,1.264638333518909],[0.13762529457509853,1.7061634155962533],[0.1749248905147572,1.9494532849506097],[0.18584015101235557,2.001737576818934],[0.18584015101235557,2.001737576818934],[0.18584015101235557,2.001737576818934],[0.18584015101235557,2.001737576818934],[0.18584015101235557,2.001737576818934],[0.18584015101235557,2.001737576818934]]],"geometry":[[0.01899288035929203,0.6457940340042114],[0.07590586692094803,1.2893556356430054],[0.17054222524166107,1.9284602403640747],[0.3025747835636139,2.560898542404175],[0.4715471863746643,3.1844840049743652],[0.6768752932548523,3.7970614433288574],[0.9178493022918701,4.396512985229492],[1.193636178970337,4.980766773223877],[1.5032826662063599,5.547802448272705],[1.8457183837890625,6.09566068649292]]},"physical_extent":[2.4548846310935915,1.0641667617346684],"decision_pose":{"x":-200.50196838378906,"y":95.0145034790039,"yaw":5.080410003662109},"minimum_full_containment_bound_m":0.06776568210122835,"minimum_audit_tolerance_bound_m":0.06676933715639721,"old_peak_outside_m":0.017830854525298787,"receipt_sha256":"eb1192275c0b32767b9fdb52592c132b4297264ed672d610c7846a08eafa60c1","samples":[{"frame":814339,"elapsed_s":0.05000000074505806,"actual_body_world":{"x":-200.35084433381013,"y":95.04611373542423,"yaw":5.856269359588623,"ex":2.4508416652679443,"ey":1.0641621351242065}},{"frame":814340,"elapsed_s":0.10000000149011612,"actual_body_world":{"x":-200.2023611545872,"y":95.07882176515146,"yaw":6.60507345199585,"ex":2.4508416652679443,"ey":1.0641621351242065}},{"frame":814341,"elapsed_s":0.15000000223517418,"actual_body_world":{"x":-200.06220526493294,"y":95.11186419826403,"yaw":7.311551570892334,"ex":2.4508416652679443,"ey":1.0641621351242065}},{"frame":814342,"elapsed_s":0.2,"actual_body_world":{"x":-199.93300744989017,"y":95.14454597921498,"yaw":7.966258525848389,"ex":2.4508416652679443,"ey":1.0641621351242065}}]}''')


class ProgressiveTrackingTests(unittest.TestCase):
    def test_bootstrap_is_explicit_and_keeps_physical_footprint(self):
        tracker=TrackingEnvelope([2.45,1.06])
        c=tracker.certificate(1.)
        self.assertTrue(c['bootstrap_only'])
        self.assertEqual(c['bound_m'],.08)
        self.assertEqual(c['bootstrap_calibration']['source_revision'],'p9')
        self.assertEqual(c['bootstrap_calibration']['decision_step'],336)
        self.assertEqual(c['physical_extent'],[2.45,1.06])
        np.testing.assert_allclose(c['effective_extent'],[2.53,1.14])

    def test_exact_tracking_at_multiple_world_headings_has_zero_residual(self):
        for yaw in (0.,45.,90.,-90.,179.):
            with self.subTest(yaw=yaw):
                tracker=TrackingEnvelope([2.45,1.06])
                p=previous(yaw=yaw,position=(31.,-12.))
                update=tracker.observe(p,actual_local(0.,.2,origin_yaw=yaw,origin=(31.,-12.)),1.2)
                self.assertTrue(update['updated'])
                self.assertLess(update['outside_m'],1e-8)

    def test_lateral_deviation_updates_measured_bound_without_uniform_margin(self):
        tracker=TrackingEnvelope([2.45,1.06])
        update=tracker.observe(previous(),actual_local(.12,.2),1.2)
        self.assertTrue(update['updated'])
        self.assertAlmostEqual(update['outside_m'],.12,places=7)
        c=tracker.certificate(1.2)
        self.assertAlmostEqual(c['bound_m'],.13,places=7)
        self.assertEqual(c['samples'][0]['source'],'L2_selected')
        self.assertEqual(c['samples'][0]['previous_frame'],900)

    def test_body_rotation_is_measured_even_when_center_tracks_exactly(self):
        tracker=TrackingEnvelope([2.45,1.06])
        update=tracker.observe(previous(),actual_local(0.,.2,yaw=3.),1.2)
        self.assertTrue(update['updated'])
        self.assertGreater(update['outside_m'],.10)
        self.assertGreater(tracker.certificate(1.2)['bound_m'],.10)

    def test_longitudinal_execution_range_and_geometry_support_are_included(self):
        tracker=TrackingEnvelope([2.45,1.06])
        p=previous()
        p['execution_bounds'][0]=(np.asarray(p['xy'])*.5).tolist()
        p['execution_bounds'][1]=(np.asarray(p['xy'])*1.5).tolist()
        p['geometry']=np.column_stack((np.zeros(31),np.arange(31)*.1)).tolist()
        update=tracker.observe(p,actual_local(0.,.28),1.2)
        self.assertTrue(update['updated'])
        self.assertEqual(update['outside_m'],0.)

    def test_recent_maximum_expires_in_decision_clock_after_two_seconds(self):
        tracker=TrackingEnvelope([2.45,1.06])
        tracker.observe(previous(),actual_local(.12,.2),1.2)
        tracker.observe(previous(now=2.),actual_local(.03,.2),2.2)
        self.assertAlmostEqual(tracker.certificate(3.19)['bound_m'],.13,places=7)
        self.assertEqual(tracker.certificate(3.21)['bound_m'],.08)
        self.assertEqual(len(tracker.certificate(3.21)['samples']),1)

    def test_missing_future_stale_and_invalid_clocks_do_not_invent_observations(self):
        tracker=TrackingEnvelope([2.45,1.06])
        self.assertFalse(tracker.observe(None,actual_local(0.,0.),1.)['updated'])
        self.assertEqual(tracker.certificate(1.)['samples'],[])
        for p,now in ((previous(now=1.3),1.2),(previous(),1.3),(previous(now=1.3),1.3)):
            self.assertFalse(tracker.observe(p,actual_local(.3,.2),now)['updated'])
        self.assertEqual(tracker.certificate(1.3)['samples'],[])
        self.assertFalse(tracker.observe(previous(now=1.3),dict(x=float('nan'),y=0.,yaw=0.),1.5)['updated'])

    def test_duplicate_and_backward_observations_are_not_double_counted(self):
        tracker=TrackingEnvelope([2.45,1.06])
        p=previous()
        self.assertTrue(tracker.observe(p,actual_local(.02,.2),1.2)['updated'])
        self.assertFalse(tracker.observe(p,actual_local(.4,.2),1.2)['updated'])
        self.assertEqual(len(tracker.certificate(1.2)['samples']),1)
        self.assertFalse(tracker.observe(previous(now=.9),actual_local(0.,.1),1.1)['updated'])
        with self.assertRaises(ValueError):tracker.certificate(1.1)

    def test_nominal_navigation_and_wrong_physical_extent_are_rejected(self):
        tracker=TrackingEnvelope([2.45,1.06])
        p=previous();p['source']='NAV_PP_V1'
        self.assertFalse(tracker.observe(p,actual_local(.2,.2),1.2)['updated'])
        p=previous();p['physical_extent']=[1.,1.]
        self.assertFalse(tracker.observe(p,actual_local(.2,.2),1.2)['updated'])
        p=previous();p['dt']=.1
        self.assertFalse(tracker.observe(p,actual_local(.2,.2),1.2)['updated'])
        self.assertEqual(tracker.certificate(1.2)['samples'],[])

    def test_certificate_clock_cannot_be_backfilled_by_an_older_observation(self):
        tracker=TrackingEnvelope([2.45,1.06])
        tracker.certificate(3.)
        self.assertFalse(tracker.observe(previous(now=2.),actual_local(.2,.2),2.2)['updated'])
        self.assertEqual(tracker.certificate(3.)['samples'],[])
        with self.assertRaises(ValueError):tracker.certificate(2.2)

    def test_reported_samples_are_detached_from_the_internal_recent_maximum(self):
        tracker=TrackingEnvelope([2.45,1.06])
        tracker.observe(previous(),actual_local(.12,.2),1.2)
        certificate=tracker.certificate(1.2)
        certificate['samples'][0]['outside_m']=0.
        self.assertAlmostEqual(tracker.certificate(1.2)['bound_m'],.13,places=7)

    def test_real_p9_first_brake_counterexample_is_covered_only_by_future_fixed_floor(self):
        fixture=RTV_FIRST_BRAKE
        tracker=TrackingEnvelope(fixture['physical_extent'])
        # This certificate exists before any of the four future observations.
        before=tracker.certificate(16.850000251084566)
        self.assertTrue(before['bootstrap_only'])
        self.assertEqual(before['samples'],[])
        self.assertEqual(before['bound_m'],.08)
        self.assertEqual(BOOTSTRAP_CALIBRATION['receipt_sha256'],fixture['receipt_sha256'])
        pose=fixture['decision_pose'];theta=math.radians(pose['yaw'])
        basis=np.array([[-math.sin(theta),math.cos(theta)],[math.cos(theta),math.sin(theta)]])
        observations=[]
        for sample in fixture['samples']:
            actual=sample['actual_body_world']
            center=(np.array([actual['x'],actual['y']])-np.array([pose['x'],pose['y']])).dot(basis)
            yaw=math.radians((actual['yaw']-pose['yaw']+180.)%360.-180.)
            corners=_corners(center,yaw,np.array([actual['ex'],actual['ey']]))
            observations.append((sample,corners))
        def peak(bound):
            physical=np.array(fixture['physical_extent'])
            return max(_outside_distance(point,_tube(fixture['previous'],sample['elapsed_s'],physical+bound))
                       for sample,corners in observations for point in corners)
        self.assertAlmostEqual(peak(.05),fixture['old_peak_outside_m'],places=12)
        self.assertGreater(peak(.05),.001)
        self.assertEqual(peak(before['bound_m']),0.)
        # A small independent bisection reproduces the required body-bound
        # threshold, rather than adding the old outside distance linearly.
        lo,hi=0.,.1
        for _ in range(38):
            mid=(lo+hi)/2.
            if peak(mid)==0.:hi=mid
            else:lo=mid
        self.assertAlmostEqual(hi,fixture['minimum_full_containment_bound_m'],places=9)
        self.assertLess(fixture['minimum_full_containment_bound_m'],BOOTSTRAP_BOUND_M)

    def test_later_error_cannot_backfill_an_already_issued_certificate(self):
        tracker=TrackingEnvelope([2.45,1.06])
        issued=tracker.certificate(1.)
        issued_extent=list(issued['effective_extent'])
        tracker.observe(previous(),actual_local(.20,.2),1.2)
        self.assertAlmostEqual(tracker.certificate(1.2)['bound_m'],.21,places=7)
        self.assertEqual(issued['bound_m'],.08)
        self.assertEqual(issued['samples'],[])
        self.assertEqual(issued['effective_extent'],issued_extent)
        with self.assertRaises(ValueError):tracker.certificate(1.)
        issued['bootstrap_calibration']['source_revision']='altered'
        self.assertEqual(tracker.certificate(1.2)['bootstrap_calibration']['source_revision'],'p9')


if __name__=='__main__':unittest.main()
