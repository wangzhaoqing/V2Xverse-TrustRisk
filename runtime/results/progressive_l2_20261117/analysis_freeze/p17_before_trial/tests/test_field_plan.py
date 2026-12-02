"""Keep development/validation identities and the actual frozen runtime auditable."""
import json
from pathlib import Path
import tempfile
import unittest

from field_campaign import case_splits, DEVELOPMENT, VALIDATION, snapshot
from field_report import frozen_policy, reused_evidence
from compare import digest


class PlanTests(unittest.TestCase):
    def test_reused_native_evidence_cannot_be_changed_by_later_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=root/'controls.jsonl';raw.write_text('{"frame":1}\n')
            (root/'EVIDENCE_REUSE.json').write_text(json.dumps(dict(files_sha256={raw.name:digest(raw)})))
            self.assertTrue(reused_evidence(dict(folder=str(root))))
            (root/'diagnostics_r18.json').write_text('{}')
            self.assertTrue(reused_evidence(dict(folder=str(root))))
            raw.write_text('{"frame":2}\n')
            self.assertFalse(reused_evidence(dict(folder=str(root))))

    def test_splits_reject_overlap_and_keep_historical_default(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(case_splits(root), (DEVELOPMENT, VALIDATION))
            plan = root/'evaluation_plan.json'
            plan.write_text(json.dumps(dict(development=['A'], validation=['B'])))
            self.assertEqual(case_splits(root), (('A',), ('B',)))
            for data in (dict(development=['A'],validation=['A']),
                         dict(development=['A','A'],validation=['B']),
                         dict(development=['A'],validation=[])):
                plan.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    case_splits(root)

    def test_new_handoff_module_is_covered_by_runtime_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = Path(__file__).resolve().parent
            snapshot(source, root/'policies/r17')
            staged = root/'cell'
            snapshot(source, staged)
            identity=json.loads((staged/'identity.json').read_text())
            (staged/'development_identity.json').write_text(json.dumps(
                dict(field_planner=True,sha256=identity)))
            record=dict(folder=str(staged),revision='r17')
            self.assertTrue(frozen_policy(root,[record]))
            path=staged/'l2_field/handoff.py'
            path.write_text(path.read_text()+'\n# mutation\n')
            # Even unchanged metadata cannot hide a changed runtime file.
            self.assertFalse(frozen_policy(root,[record]))


if __name__=='__main__':
    unittest.main()
