import copy,math,unittest
from prediction_contract import prepare_shadow,validate,world_to_local
def packet():
    return dict(version='TR_PREDICTION_PACKET_V1',coordinate_frame='carla_world_xy_m',target_id='track1',actor_class='PEDESTRIAN',model_id='synthetic_only',config_hash='0'*64,reference_frame=0,source='rsu',clock_id='carla_sim_seconds',
        observed_at=0.,reference_time=0.,issued_at=0.,received_at=0.,status='VALID',future_timestamps=[.1*(i+1) for i in range(50)],
        trajectories_world_xy=[[[.1*(i+1),float(k)] for i in range(50)] for k in range(6)],mode_weights=[1./6]*6,
        valid_mask=[[True]*50 for _ in range(6)],extrapolated_mask=[[False]*50 for _ in range(6)],history_observed_mask=[True]*30,history_imputed_mask=[False]*30,uncertainty=None)
class ContractTests(unittest.TestCase):
    def test_zero_and_delayed_consumer_grids_keep_all_modes_and_absolute_time(self):
        p=packet();before=copy.deepcopy(p)
        for delay in [0.,.2,.4,.6]:
            r=prepare_shadow(p,delay,dict(x=0.,y=0.,yaw=0.));self.assertEqual(len(r['all_modes_world']),6);self.assertAlmostEqual(r['all_modes_world'][0][0][0],delay+.2)
            self.assertEqual(r['all_modes_right_forward'][1][0],[1.,delay+.2]);self.assertFalse(r['controls_written']);self.assertFalse(r['legacy_consumer_ready']);self.assertIsNone(r['sigma'])
        self.assertEqual(p,before)
    def test_no_future_tail_extrapolation_or_unknown_to_free(self):
        r=prepare_shadow(packet(),.6,dict(x=0.,y=0.,yaw=0.),.1,50)
        self.assertEqual(sum(r['valid_mask'][0]),44);self.assertIsNone(r['all_modes_world'][0][-1]);self.assertFalse(r['extrapolated_mask'][0][-1])
        r=prepare_shadow(packet(),6.,dict(x=0.,y=0.,yaw=0.));self.assertEqual(r['status'],'EXPIRED_OR_INVALID_UNKNOWN')
    def test_masks_probabilities_nonfinite_clocks_and_gt_rejected(self):
        for mutation in [lambda p:p.update(received_at=2.),lambda p:p.update(mode_weights=[1.]*6),lambda p:p['trajectories_world_xy'][0][0].__setitem__(0,float('nan')),
            lambda p:p['history_imputed_mask'].__setitem__(0,True),lambda p:p.update(clock_id='other_clock'),lambda p:p.update(future_gt_world_xy=[]),lambda p:p['future_timestamps'].__setitem__(0,0.)]:
            p=packet();mutation(p)
            with self.assertRaises(ValueError):validate(p,1.)
    def test_missing_mode_sample_not_interpolated_through_hole(self):
        p=packet();p['valid_mask'][0][1]=False
        r=prepare_shadow(p,.05,dict(x=0.,y=0.,yaw=0.));self.assertFalse(r['valid_mask'][0][0]);self.assertTrue(r['valid_mask'][1][0])
    def test_world_axes_and_yaw_match_frozen_convention(self):
        self.assertAlmostEqual(world_to_local([0.,10.],dict(x=0.,y=0.,yaw=90.))[1],10.)
        self.assertAlmostEqual(world_to_local([10.,0.],dict(x=0.,y=0.,yaw=90.))[0],-10.)
    def test_unavailable_and_calibrated_sigma_explicit(self):
        p=packet();p.update(status='UNAVAILABLE',failure_reason='lost track');r=prepare_shadow(p,1.,dict(x=0.,y=0.,yaw=0.));self.assertEqual(r['status'],'UNAVAILABLE_UNKNOWN')
        p=packet();p['uncertainty']=dict(kind='isotropic_position_std_m',calibration_id='synthetic_cal',values=[[.3]*50 for _ in range(6)])
        r=prepare_shadow(p,0.,dict(x=0.,y=0.,yaw=0.));self.assertAlmostEqual(r['sigma'][0][0],.3);self.assertFalse(r['legacy_consumer_ready'])
if __name__=='__main__':unittest.main()
