import copy
import unittest
from audit_motion_support import check_frame


def known():
    return dict(source='ego',id=5,hits=3,age=0.,velocity_momentum=.5,
        extent=[2.,1.],yaw=0.,xy=[[0.,0.],[0.,2.],[0.,4.]],
        velocity_initialization_correction=dict(observed_hits=3,momentum=.5,normalization=.75,
            original_velocity=[0.,7.5],corrected_velocity=[0.,10.]))


def cold():
    return dict(source='rsu',id=9,hits=1,age=.2,velocity_momentum=.5,
        extent=[2.,1.],yaw=0.,xy=[[0.,-2.]]*3,
        extent_knots=[[9.,8.],[16.,15.],[23.,22.]],
        motion_support=dict(state='velocity_unobserved',speed_bound_mps=35.))


class AuditTests(unittest.TestCase):
    def check(self,tracks):return check_frame(dict(step=12,dt=.2,tracks=tracks))
    def test_correct_unknown_and_ema(self):
        c,e=self.check([known(),cold()]);self.assertFalse(e);self.assertEqual(sum(c.values()),2)
    def test_underestimated_unknown_box_rejected(self):
        t=cold();t['extent_knots'][1]=[2.,1.];self.assertTrue(self.check([t])[1])
    def test_incorrect_correction_rejected(self):
        t=known();t['velocity_initialization_correction']['corrected_velocity']=[0.,7.5]
        self.assertTrue(self.check([t])[1])
    def test_one_hit_without_support_rejected(self):
        t=cold();del t['motion_support'];self.assertTrue(self.check([t])[1])
    def matched(self):
        t=cold();del t['extent_knots'];t['xy']=copy.deepcopy(known()['xy'])
        t['motion_support']=dict(state='independent_observed_velocity',anchor_source='ego',anchor_id=5,
            anchor_hits=3,anchor_age_s=0.,velocity_mps=[0.,10.])
        return t
    def test_same_capture_geometry_valid(self):
        self.assertFalse(self.check([known(),self.matched()])[1])
    def test_missing_anchor_invalid(self):self.assertTrue(self.check([self.matched()])[1])
    def test_remote_object_cannot_supply_motion(self):
        t=self.matched();t['xy']=[[20.,0.],[20.,2.],[20.,4.]]
        self.assertTrue(self.check([known(),t])[1])
    def test_expired_anchor_invalid(self):
        t=known();t['age']=.4;self.assertTrue(self.check([t,self.matched()])[1])
    def tracklet(self):
        a=known();a['age']=.6;t=self.matched()
        t['motion_support'].update(state='capture_aligned_tracklet_velocity',anchor_age_s=.6,
            capture_time_gap_s=.4,new_measured_center=[0.,-2.],anchor_measured_center=[0.,-6.],
            velocity_kind='new_capture_displacement')
        return a,t
    def test_valid_tracklet_capture_difference(self):
        self.assertFalse(self.check(list(self.tracklet()))[1])
    def test_invented_tracklet_capture_rejected(self):
        a,t=self.tracklet();t['motion_support']['anchor_measured_center']=[0.,-8.]
        self.assertTrue(self.check([a,t])[1])
    def test_tracklet_zero_time_displacement_rejected(self):
        a,t=self.tracklet();a['age']=.2;t['motion_support'].update(anchor_age_s=.2,capture_time_gap_s=0.,anchor_measured_center=[0.,-2.])
        self.assertTrue(self.check([a,t])[1])

if __name__=='__main__':unittest.main()
