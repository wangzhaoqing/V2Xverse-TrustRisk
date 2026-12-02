"""Current-frame vetoes and bounded continuity preference in the optional policy."""
import unittest
from unittest.mock import patch

import numpy as np

from l2_field import test_risk_planner as fixtures
from variants.stable_continuation.l2_field import risk_planner as stable
from l2_field.field import OccupancyField


class WaitingVariantTests(unittest.TestCase):
    def checked_search(self, veto=False, gap=.1):
        fixture=fixtures.RiskPlannerTests()
        manager=fixture.manager()
        native=fixtures.native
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
        with patch.object(stable,'score',side_effect=cost), \
             patch.object(native,'validate_road',return_value={'ok':True}):
            candidate,_,_,records=stable.search(OccupancyField([],.2),manager,native,route,
                selected,0.,0.,recovery=True,preferred_path=preferred)
        return candidate,records,preferred

    def test_current_safe_geometry_survives_small_cost_changes(self):
        candidate,_,preferred=self.checked_search()
        self.assertEqual(candidate.path.name,preferred)

    def test_current_native_veto_or_material_cost_change_breaks_continuity(self):
        candidate,records,preferred=self.checked_search(veto=True)
        self.assertNotEqual(candidate.path.name,preferred)
        self.assertTrue(any(r['path'].startswith(preferred) and r['gate']=='native_safety' for r in records))
        candidate,_,preferred=self.checked_search(gap=1.)
        self.assertNotEqual(candidate.path.name,preferred)
