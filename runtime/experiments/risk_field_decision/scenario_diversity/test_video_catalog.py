import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import video_catalog as catalog
from shared_pair_gate import video_verified


class CatalogTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        results = self.root / 'results'
        results.mkdir()
        plan = results / 'plan.json'
        plan.write_text(json.dumps([dict(case='Scenario1_Test', kind='Test')]))
        metadata = results / 'catalog'
        for name, value in dict(RESULTS=results, ROOTS=(results,), METADATA=metadata,
                                MANIFEST=metadata/'manifest.json', PLAN=plan,
                                DIRECTORY=self.root/'录像').items():
            mock = patch.object(catalog, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def trial(self, campaign, method, frozen, valid=True):
        base = self.root / 'results' / campaign
        folder = base / 'Scenario1_Test' / method / 'attempt_1'
        folder.mkdir(parents=True)
        (base/'candidate_manifest.json').write_text(json.dumps(dict(frozen_at=frozen)))
        (folder/'result.json').write_text(json.dumps(dict(native_records=[1])))
        (folder/'video_receipt.json').write_text(json.dumps(dict(coverage_verified=valid,
            frames=10, presentation_quality='HIGH_720P_V1')))
        (folder/'video_quality.json').write_text(json.dumps(dict(passed=valid, decoded_frames=10)))
        (folder/(method+'_CARLA和BEV.mp4')).write_bytes(campaign.encode())
        return folder

    def test_move_and_replace_do_not_credit_wrong_trial(self):
        old = self.trial('old', 'P26', '2026-12-01T00:00:00')
        baseline = self.trial('old', 'M2', '2026-12-01T00:00:00')
        catalog.synchronize(initialize=True)
        self.assertTrue(video_verified(old, 'P26'))
        self.assertTrue(video_verified(baseline, 'M2'))
        self.assertFalse((old/'P26_CARLA和BEV.mp4').exists())
        new = self.trial('new', 'P26', '2026-12-02T00:00:00')
        catalog.synchronize()
        self.assertTrue(video_verified(new, 'P26'))
        self.assertFalse(video_verified(old, 'P26'))
        self.assertEqual(len(list(catalog.DIRECTORY.rglob('*.mp4'))), 2)
        (new/'result.json').write_text('{}')
        self.assertFalse(video_verified(new, 'P26'))

    def test_incomplete_new_export_preserves_previous_video(self):
        old = self.trial('old', 'P26', '2026-12-01T00:00:00')
        self.trial('old', 'M2', '2026-12-01T00:00:00')
        catalog.synchronize(initialize=True)
        bad = self.trial('bad', 'P26', '2026-12-02T00:00:00', valid=False)
        catalog.synchronize()
        self.assertTrue(video_verified(old, 'P26'))
        self.assertFalse(video_verified(bad, 'P26'))

    def test_refuses_incomplete_initial_collection(self):
        folder = self.trial('old', 'M2', '2026-12-01T00:00:00')
        with self.assertRaises(RuntimeError):
            catalog.synchronize(initialize=True)
        self.assertTrue((folder/'M2_CARLA和BEV.mp4').exists())


if __name__ == '__main__':
    unittest.main()
