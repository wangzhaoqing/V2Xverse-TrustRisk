"""First held-command contact checks the whole declared bank, not clear nodes."""
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from variants.progressive_l2.l2_field import prefix_contact as pc


def bank(kind='straight'):
    times=np.arange(41)*.005
    branches=[]
    for index in range(30):
        x=np.zeros(41);y=times.copy();yaw=np.zeros(41)
        if kind=='internal_excursion':x=5.*(1.-np.abs(times-.1)/.1);y[:]=0.
        if kind=='mixed_only':x=(1. if index%2 else -1.)*5.*times;y=2.*times
        if kind=='rotating':y[:]=0.;yaw=times/.2*math.pi/2.
        branches.append(dict(times_s=times.tolist(),local_poses=np.column_stack((x,y,yaw)).tolist()))
    return dict(contract='synthetic_pwl_bank',branches=branches,
                residual_envelope=copy.deepcopy(pc.RESIDUAL_ENVELOPE))


def track(x=5.,y=5.,source='fused',size=(.03,.03),sigma=.1):
    return dict(source=source,id=1,xy=[[x,y]]*11,sigma=[sigma]*11,
                extent=list(size),yaw=0.,confidence=.9)


def check(model=None,tracks=None,extent=(.05,.02),dt=.2):
    result=pc.certify_prefix_contact(NS(tracks=[track()] if tracks is None else tracks,dt=dt),
                                    bank() if model is None else model,extent)
    json.dumps(result,allow_nan=False)
    return result


class PrefixContactTests(unittest.TestCase):
    def test_target_inside_only_previous_propulsion_response_vetoes_command(self):
        from variants.progressive_l2.l2_field.execution_prefix import generate_prefixes
        request=dict(initial_forward_mps=2.,initial_actor_right_mps=0.,initial_yaw_rate_rad_s=0.,
            prior_applied_throttle=0.,rear_to_actor_forward_m=1.4,command=dict(steer=0.,throttle=0.,brake=.375),
            physics=dict(wheelbase_m=2.8,maximum_steer_angle_rad=1.,steering_curve_kmh=[]),hold_s=.2,dt_s=.005,
            command_kind='prepared_L2_GEOMETRIC_ACCEL_V2')
        # With the 4 cm residual square, coasting reaches 0.49 m at the
        # front tip. Continued propulsion can carry that tip past 0.60 m.
        target=[track(0.,.54,size=(.01,.01))]
        self.assertTrue(check(generate_prefixes(request),target)['ok'])
        request['prior_applied_throttle']=.75
        self.assertFalse(check(generate_prefixes(request),target)['ok'])

    def test_far_and_empty_fields_pass_without_gaussian_hard_margin(self):
        for sigma in (.001,100.):
            proof=check(tracks=[track(sigma=sigma)])
            self.assertTrue(proof['ok'],proof)
            self.assertEqual(proof['contract'],pc.CONTRACT)
            self.assertTrue(proof['all_bank_mixtures_enclosed'])
            self.assertFalse(proof['sigma_used_for_hard_contact'])
            self.assertFalse(proof['dynamics_guarantee'])
        self.assertTrue(check(tracks=[])['ok'])

    def test_direct_contact_cannot_pass(self):
        self.assertFalse(check(tracks=[track(0.,.1)])['ok'])

    def test_bank_mixtures_cannot_use_individually_clear_branch_fallback(self):
        proof=check(bank('mixed_only'),[track(0.,.4)])
        self.assertFalse(proof['ok'],proof)
        self.assertGreater(proof['subdivisions'],0)

    def test_whole_hold_must_include_internal_actor_excursion(self):
        proof=check(bank('internal_excursion'),[track(5.,0.)])
        self.assertFalse(proof['ok'],proof)
        self.assertFalse(proof['hypotheses'][0]['whole_hold_broadphase'])

    def test_target_internal_prediction_knot_cannot_be_skipped(self):
        target=track(5.,0.)
        target.update(xy=[[5.,0.],[0.,.1],[5.,0.]]+[[5.,0.]]*38,sigma=[.1]*41)
        proof=check(tracks=[target],dt=.05)
        self.assertFalse(proof['ok'],proof)

    def test_rotating_long_body_sweeps_clear_endpoint_obstacle(self):
        proof=check(bank('rotating'),[track(.74,.74,size=(.01,.01))],extent=(1.1,.01))
        self.assertFalse(proof['ok'],proof)

    def test_fixed_residual_square_is_hard_contact_support(self):
        # At .2 the body right edge is .02 and B=.04; target starts .055.
        proof=check(tracks=[track(.065,.2,size=(.005,.01))])
        self.assertFalse(proof['ok'],proof)

    def test_all_real_sources_are_included_and_early_failure_truthful(self):
        for source in ('fused','ego','rsu'):
            others=[track(source=s) for s in ('fused','ego','rsu') if s!=source]
            proof=check(tracks=[track(0.,.1,source=source)]+others)
            self.assertFalse(proof['ok'])
            self.assertEqual(proof['hypotheses_provided'],3)
            self.assertEqual(proof['hypotheses_checked'],1)
            self.assertFalse(proof['all_provided_hypotheses_checked'])
            self.assertIsNone(proof['hypotheses'][1]['ok'])

    def test_invalid_and_incomplete_sources_fail_closed(self):
        for source in ('oracle','unknown'):
            self.assertFalse(check(tracks=[track(source=source)])['ok'])
        short=track();short.update(xy=[[5.,5.]]*2,sigma=[.1]*2)
        self.assertFalse(check(tracks=[short])['ok'])

    def test_clock_origin_unwrapped_yaw_and_fixed_buffer_are_mandatory(self):
        edits=[lambda b:b['branches'][0]['times_s'].__setitem__(-1,.21),
               lambda b:b['branches'][0]['local_poses'][0].__setitem__(0,.001),
               lambda b:b['branches'][0]['local_poses'][3].__setitem__(2,4.),
               lambda b:b['residual_envelope'].__setitem__('maximum_offset_m',.039),
               lambda b:b.pop('residual_envelope')]
        for edit in edits:
            model=bank();edit(model)
            self.assertFalse(check(model)['ok'])

    def test_prefix_inputs_are_not_mutated(self):
        model=bank();original=copy.deepcopy(model)
        check(model)
        self.assertEqual(model,original)

    def test_interval_budget_cannot_silently_accept(self):
        before=pc.MAX_INTERVALS_PER_TRACK
        try:
            pc.MAX_INTERVALS_PER_TRACK=1
            proof=check(tracks=[track(0.,.1)])
            self.assertFalse(proof['ok'])
            self.assertEqual(proof['hypotheses'][0]['reason'],'prefix_contact_interval_budget')
        finally:pc.MAX_INTERVALS_PER_TRACK=before


if __name__=='__main__':unittest.main()
