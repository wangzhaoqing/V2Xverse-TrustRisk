import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from occlusion_guard import OcclusionGuard, screens_pedestrian, stage


class TestOcclusionGuard(unittest.TestCase):
    def setUp(self):
        self.guard = OcclusionGuard()
        self.car = dict(label=0, source='ego', id=2, xy=[[2.,3.]], extent=[2.,1.], yaw=0.)
        self.ped = dict(label=1, source='fused', id=12, xy=[[5.,8.]])

    def observe(self, level=3, command=0., reason='no_admissible_candidate_l3', tracks=None, now=1.):
        return self.guard.evaluate(level, command, reason, [self.car,self.ped] if tracks is None else tracks,
                                   4., [2.5,1.1], now)

    def test_clip_and_dropout(self):
        self.assertEqual(self.observe()['reason'],'screened_reachable_pedestrian')
        self.assertIsNotNone(self.observe(tracks=[],now=1.4))
        self.assertIsNone(self.observe(tracks=[],now=1.8))

    def test_open_view_and_behind(self):
        self.assertFalse(screens_pedestrian(self.car,[-6.,7.]))
        self.assertFalse(screens_pedestrian(self.car,[0.,-8.]))
        self.assertFalse(screens_pedestrian(self.car,[.3,.3]))

    def test_distant_pedestrian(self):
        self.ped['xy']=[[15.,18.]]
        self.assertIsNone(self.observe())

    def test_only_native_emergency(self):
        self.assertIsNone(self.observe(level=2))
        self.assertIsNone(self.observe(command=.3))
        self.assertIsNotNone(self.observe(reason='ghost_vru_direct_l3',tracks=[]))
        self.assertIsNone(self.observe(tracks=[]))

    def test_native_clear_and_clock_reset(self):
        self.observe()
        self.assertIsNone(self.observe(level=2,now=1.05))
        self.assertIsNone(self.observe(tracks=[],now=1.1))
        self.observe(now=2.)
        self.assertIsNone(self.observe(tracks=[],now=.2))

    def test_staged_arbitration(self):
        root=Path(__file__).resolve().parents[3]
        source=root/'results/p26_junction_connector_20261127/policy/l2_field/risk_planner.py'
        with TemporaryDirectory() as folder:
            package=Path(folder)/'l2_field'; package.mkdir()
            staged=package/'risk_planner.py';shutil.copyfile(str(source),str(staged))
            stage(folder); text=staged.read_text()
            self.assertLess(text.index('manager._progressive_must_stop=True'),text.index('native_emergency_veto=stop'))
            self.assertLess(text.index('native_emergency_veto=stop'),text.index('            if nominal is not None:\n                proof'))
            self.assertTrue((package/'occlusion_guard.py').is_file())


if __name__=='__main__':
    unittest.main()
