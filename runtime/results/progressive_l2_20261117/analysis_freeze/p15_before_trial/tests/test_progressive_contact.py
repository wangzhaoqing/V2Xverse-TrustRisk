"""Contact certificates reject swept contacts that clear point samples miss."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from variants.progressive_l2.l2_field.contact import continuous_contact, CONTRACT


def candidate(points=None, bounds=None, geometry=None):
    points=np.column_stack((np.zeros(10),np.linspace(.8,8.,10))) if points is None else np.asarray(points,dtype=float)
    return NS(waypoints=points,execution_bounds=[points.copy(),points.copy()] if bounds is None else bounds,
              path=NS(points=points.copy() if geometry is None else np.asarray(geometry,dtype=float)))


def track(xy=None, source='fused', size=(.3,.3), sigma=.3):
    return dict(xy=[[10.,10.]]*11 if xy is None else np.asarray(xy,dtype=float).tolist(),
                sigma=[sigma]*11,extent=list(size),yaw=0.,confidence=.9,source=source,id=np.int64(3))


def certify(paths, tracks, extent=(.4,.2), dt=.2):
    result=continuous_contact(NS(tracks=tracks,dt=.2),paths,dt,extent)
    json.dumps(result,allow_nan=False)
    return result


class ProgressiveContactTests(unittest.TestCase):
    def test_clear_model_and_soft_gaussian_tails(self):
        path=candidate()
        for sigma in (.05,10.):
            proof=certify(path,[track([[2.,4.]]*11,sigma=sigma)])
            self.assertTrue(proof['ok'],proof)
            self.assertEqual(proof['contract'],CONTRACT)
            self.assertFalse(proof['sigma_used_for_hard_contact'])
            self.assertGreater(proof['min_clearance_lower_bound_m'],0.)
        self.assertTrue(certify(path,[])['ok'])

    def test_current_overlap_rejected(self):
        proof=certify(candidate(),[track([[0.,0.]]*11)])
        self.assertFalse(proof['ok'])
        self.assertEqual(proof['reason'],'predicted_footprint_contact')
        self.assertEqual(proof['hypotheses'][0]['contact']['time_s'],0.)

    def test_fast_crossing_between_even_point_one_second_samples(self):
        stationary=candidate(np.zeros((10,2)))
        crossing=track([[-1.,0.],[3.,0.]]+[[3.,0.]]*9,size=(.04,.04))
        proof=certify(stationary,[crossing],extent=(.04,.04))
        self.assertFalse(proof['ok'])
        self.assertGreater(proof['subdivisions'],0)
        self.assertAlmostEqual(proof['hypotheses'][0]['contact']['time_s'],.05)

    def test_rotating_long_body_sweeps_clear_endpoints(self):
        points=np.array([[0.,.01],[.01,.01]]+[[.01,.01]]*8)
        obstacle=track([[.78,.78]]*11,size=(.025,.025))
        proof=certify(candidate(points),[obstacle],extent=(1.2,.08))
        self.assertFalse(proof['ok'])
        self.assertIn(proof['reason'],('predicted_footprint_contact','swept_separation_unproven'))

    def test_fast_execution_bound_is_not_ignored(self):
        nominal=np.column_stack((np.zeros(10),np.linspace(.2,2.,10)))
        slow=np.column_stack((np.zeros(10),np.linspace(.1,1.,10)))
        fast=np.column_stack((np.zeros(10),np.linspace(.6,6.,10)))
        geometry=np.column_stack((np.zeros(20),np.linspace(.4,8.,20)))
        proof=certify(candidate(nominal,[slow,fast],geometry),[track([[0.,5.]]*11)])
        self.assertFalse(proof['ok'])
        self.assertEqual(proof['hypotheses'][0]['contact']['execution'],'fast')

    def test_any_single_source_contact_is_a_hard_contact(self):
        for source in ('fused','ego','rsu'):
            modes=[track(source=s) for s in ('fused','ego','rsu') if s!=source]
            modes.append(track([[0.,0.]]*11,source=source))
            proof=certify(candidate(),modes)
            self.assertFalse(proof['ok'])
            self.assertEqual(proof['hypotheses'][-1]['source'],source)

    def test_same_space_at_distinct_times_is_feasible(self):
        times=np.arange(11)*.2
        crossing=track(np.column_stack((6.*(times-.6),np.full(11,6.))))
        proof=certify(candidate(),[crossing])
        self.assertTrue(proof['ok'],proof)

    def test_entire_curved_arc_between_execution_bounds_is_covered(self):
        geometry=np.array([[0.,2.],[2.,2.],[2.,4.]])
        source=np.vstack(([0.,0.],geometry));arc=np.array([0.,2.,4.,6.])
        def along(distance):return np.column_stack([np.interp(distance,arc,col) for col in source.T])
        times=np.arange(1,11)*.2
        nominal=along(.5*times);slow=along(.25*times);fast=along(3.*times)
        knots=np.arange(11)*.2
        # Object touches the bend only at t=1, while fast is already past it
        # and slow/nominal have not reached it. An intermediate response can
        # nevertheless occupy that bend, and must not be omitted from the tube.
        object_xy=np.column_stack((-10.*np.abs(knots-1.),np.full(11,2.)))
        proof=certify(candidate(nominal,[slow,fast],geometry),[track(object_xy,size=(.05,.05))],extent=(.1,.05))
        self.assertFalse(proof['ok'])

    def test_invalid_or_incomplete_forecasts_fail_closed(self):
        malformed=[]
        one=track();one['xy']=one['xy'][:-1];one['sigma']=one['sigma'][:-1];malformed.append(one)
        one=track();one['sigma'][3]=float('nan');malformed.append(one)
        one=track();one['extent'][0]=-1.;malformed.append(one)
        one=track();one['source']='unverified';malformed.append(one)
        one=track();one['xy'][4][0]=float('inf');malformed.append(one)
        for obstacle in malformed:
            proof=certify(candidate(),[obstacle])
            self.assertFalse(proof['ok'])
            self.assertEqual(proof['reason'],'invalid_contact_input')
        self.assertFalse(certify(candidate(),[track()],dt=.1)['ok'])
        invalid=candidate();invalid.execution_bounds=[]
        self.assertFalse(certify(invalid,[track()])['ok'])
        invalid=candidate();invalid.execution_bounds[1][4,0]=1.
        self.assertFalse(certify(invalid,[track()])['ok'])


if __name__=='__main__':unittest.main()
