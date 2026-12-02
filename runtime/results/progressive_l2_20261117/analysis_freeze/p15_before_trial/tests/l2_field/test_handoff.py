"""Reject the actual cross-lane nominal handoff observed in R3A testing."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from .handoff import install, route_alignment


class HandoffTests(unittest.TestCase):
    def reference(self, lateral=0., angle=0.):
        tangent = np.array([np.sin(angle), np.cos(angle)])
        normal = np.array([tangent[1], -tangent[0]])
        return np.linspace(.8, 8., 10)[:, None]*tangent+lateral*normal

    def test_lateral_and_heading_must_both_settle(self):
        for lateral, angle in [(3.5, 0.), (0., .15), (.4, 0.)]:
            self.assertFalse(route_alignment(self.reference(lateral, angle))['ok'])
        self.assertTrue(route_alignment(self.reference(.1, .05))['ok'])
        self.assertTrue(route_alignment(self.reference(.27, .03))['ok'])
        self.assertFalse(route_alignment(self.reference(.27, .03),lane_width=2.8)['ok'])
        self.assertFalse(route_alignment(None)['ok'])

    def test_raw_topology_and_resync_do_not_bypass_execution_guard(self):
        reference = self.reference(3.5)
        agent = NS(step=10, _tr_recovery_route_path=lambda step:reference)
        manager = NS(_planner_route_aligned=lambda *a, **kw:(True, '2/4'),
            _guarded_forward_handoff_ready=lambda *a, **kw:(True, 'resynced'),
            _motion_profiles_for_path=lambda p:[NS(speed_cap=5.)],
            _post_bypass_active=True, _adaptive_speed_cap=1.2,
            _current_waypoint_and_transform=lambda ego:(None,None,NS(lane_width=3.5),None),
            _ego_extent=lambda:(2.45,1.064),
            _current_ego_actor=object(), _post_bypass_forward_handoff_frames=2)
        module = NS(validate_road=lambda *a:{'ok':True})
        install(agent, manager, module)
        path = NS(name='post_bypass_lane', points=self.reference())
        self.assertFalse(manager._planner_route_aligned(path.points, object())[0])
        self.assertFalse(manager._guarded_forward_handoff_ready(NS(path=path),planner_resynced=True)[0])
        self.assertEqual(manager._post_bypass_forward_handoff_frames, 0)
        self.assertEqual(manager._motion_profiles_for_path(path)[0].speed_cap, 1.2)
        reference = self.reference()
        self.assertTrue(manager._planner_route_aligned(path.points, object())[0])
        module.validate_road = lambda *a:{'ok':False}
        self.assertFalse(manager._planner_route_aligned(path.points, object())[0])
        self.assertFalse(manager._guarded_forward_handoff_ready(NS(path=path))[0])
        manager._post_bypass_active = False
        self.assertEqual(manager._motion_profiles_for_path(path)[0].speed_cap, 5.)


if __name__ == '__main__':
    unittest.main()
