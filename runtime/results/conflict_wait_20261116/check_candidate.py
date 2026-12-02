"""Test a candidate in isolation; do not change the accepted default policy."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path('/home/wangzhaoqing/V2Xverse/runtime')
HERE = Path(__file__).resolve().parent
EXPERIMENT = ROOT/'experiments/risk_field_decision'
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(0, str(HERE/'work_policy'))
import l2_field
l2_field.__path__.append(str(EXPERIMENT/'l2_field'))
from l2_field.test_risk_planner import RiskPlannerTests, native
from l2_field.risk_planner import search
from l2_field.field import OccupancyField


class ContinuityTest(unittest.TestCase):
    def run_search(self, veto=False, gap=.1):
        fixture=RiskPlannerTests()
        manager=fixture.manager()
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        path=native.PathCandidate('keep',route);path.nominal_speed=.1
        selected=manager._combine_path_profile(path,native.MotionProfile('cruise','cruise',1.))
        fixture.evaluate(selected)
        preferred='field_field_offset_-0.45_d3.0'
        def cost(field,candidate,*args):
            value=0. if candidate is selected else -1.+(gap if candidate.path.name==preferred else 0.)
            return dict(mean=0.,peak=0.,cost=value,progress_m=1.,lateral_error_m=0.)
        def evaluate(candidate,*args):
            fixture.evaluate(candidate)
            if veto and candidate.path.name==preferred:
                candidate.metrics.admissible_safe=False
            return candidate
        manager._evaluate_candidate=evaluate
        with patch('l2_field.risk_planner.score',side_effect=cost), \
             patch.object(native,'validate_road',return_value={'ok':True}):
            candidate,_,_,records=search(OccupancyField([],.2),manager,native,route,selected,
                                       0.,0.,recovery=True,preferred_path=preferred)
        return candidate,records,preferred

    def test_same_safe_geometry_is_stable_across_small_cost_changes(self):
        candidate,_,preferred=self.run_search()
        self.assertEqual(candidate.path.name,preferred)

    def test_current_native_veto_and_material_cost_change_break_continuity(self):
        candidate,records,preferred=self.run_search(veto=True)
        self.assertNotEqual(candidate.path.name,preferred)
        self.assertTrue(any(r['path'].startswith(preferred) and r['gate']=='native_safety' for r in records))
        candidate,_,preferred=self.run_search(gap=1.)
        self.assertNotEqual(candidate.path.name,preferred)


if __name__=='__main__':
    names=['test_decision','test_campaign','test_anticipation','test_progress','test_sweep',
           'test_field_analysis','test_field_plan','l2_field.test_field','l2_field.test_bypass',
           'l2_field.test_stationary','l2_field.test_risk_planner','l2_field.test_corridor',
           'l2_field.test_handoff','bev.test_risk_layer']
    suite=unittest.defaultTestLoader.loadTestsFromNames(names)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ContinuityTest))
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
