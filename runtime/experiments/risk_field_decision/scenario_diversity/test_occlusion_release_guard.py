import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from occlusion_release_guard import ConfirmedCrossingGuard, visible_ribbon
from stage_crossing_guard import stage


def track(label, ident, xy, age=0.):
    return dict(label=label,id=ident,source='fused',extent=[.3,.3] if label==1 else [2.,1.],
                xy=[xy]*11,age=age,yaw=0.)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.guard=ConfirmedCrossingGuard()
        self.car=track(0,11,[2.,3.])
        self.ped=track(1,17,[5.,8.])
        self.observe(0.,[self.car,self.ped],v=4.)

    def observe(self,t,tracks,v=0.,level=3,free=None):
        return self.guard.evaluate(level,0.,'no_admissible_candidate_l3',tracks,v,[2.5,1.],
                                   t,np.zeros(2),0.,coverage=free)

    def test_stopping_and_missing_targets_do_not_clear(self):
        for t in np.arange(.2,3.,.2):
            self.assertIsNotNone(self.observe(t,[self.car,self.ped] if t<1 else []))
        self.assertIsNotNone(self.guard.pending)

    def test_release_requires_measured_crossing_stays_clear(self):
        for t in np.arange(.2,2.,.2):
            self.observe(t,[])
        out = track(1,36,[-2.6,8.])
        for t in [2.,2.2,2.4]:
            answer=self.observe(t,[out])
        self.assertIsNone(answer)
        self.assertEqual(self.guard.last_release['reason'],'observed_crossing_clear')

    def test_missing_decision_resets_release_confirmation(self):
        self.observe(2.,[track(1,36,[-2.6,8.])])
        self.assertIsNotNone(self.observe(2.8,[track(1,36,[-2.6,8.])]))

    def test_coverage_cannot_overrule_native_emergency(self):
        for t in [1.,1.2,1.4]: self.assertIsNotNone(self.observe(t,[],free=lambda p:True))
        for t in [2.,2.2,2.4]: decision=self.observe(t,[],level=2,free=lambda p:True)
        self.assertIsNone(decision)
        self.assertEqual(self.guard.last_release['reason'],'dual_lidar_crossing_ribbon_observed_clear')

    def test_changes_to_another_tracks_identity_do_not_clear(self):
        self.observe(.2,[track(1,77,[-10.,8.])])
        self.assertEqual(self.guard.pending['current_key'],['fused',17])

    def test_ray_coverage_requires_visible_columns_and_rejects_partial_or_occupied(self):
        p=dict(width=1.,initial_x=3.,cross_y=8.,length=1.)
        xs=np.linspace(-1.7,3.5,int(math.ceil(5.2/.4))+1)
        ys=np.linspace(6.,10.,int(math.ceil(4./.4))+1)
        xx,yy=np.meshgrid(xs,ys);cells=np.column_stack((xx.ravel(),yy.ravel()))
        sensors=[]
        for xyz in ([0.,0.,1.],[4.,2.,4.]):
            origin=np.array(xyz)
            targets=np.vstack([np.column_stack((cells,np.full(len(cells),z))) for z in (.6,1.4)])
            ends=origin+2.*(targets-origin)
            sensors.append((origin,ends))
        self.assertTrue(visible_ribbon(p,sensors))
        self.assertFalse(visible_ribbon(p,sensors[:1]))
        self.assertFalse(visible_ribbon(p,[(o,e[:2]) for o,e in sensors]))
        origin,ends=sensors[0]; sensors[0]=(origin,np.vstack((ends,[0.,8.,1.])))
        self.assertFalse(visible_ribbon(p,sensors))

    def test_stage(self):
        root=Path(__file__).resolve().parents[3]
        src=root/'results/decision_research_20261202/integrated_v1/Scenario3_DynamicObjectCrossing/P26/attempt_1/l2_field/risk_planner.py'
        with TemporaryDirectory() as d:
            package=Path(d)/'l2_field';package.mkdir();shutil.copyfile(str(src),str(package/'risk_planner.py'))
            stage(d);p=(package/'risk_planner.py').read_text()
            self.assertLess(p.index('from .occlusion_release_guard'),p.index("if not hasattr(self, '_occlusion_guard')"))
