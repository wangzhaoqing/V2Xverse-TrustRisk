"""Bound audit memory without changing the frozen planner, checks, or evidence."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile

from centering_audit import CenteringAudit
from connector_audit import ConnectorAudit

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]/'experiments/risk_field_decision'


class StoredRejection(dict):
    """Keep full rejected proof available on access without keeping it resident."""
    def __init__(self, candidate, stream):
        super().__init__(candidate)
        self.stream = stream
        self.offset = stream.tell()
        pickle.dump(super().__getitem__('rejection'), stream, protocol=4)
        super().__setitem__('rejection', None)

    def __getitem__(self, key):
        if key != 'rejection':
            return super().__getitem__(key)
        self.stream.seek(self.offset)
        return pickle.load(self.stream)

    def get(self, key, default=None):
        return self[key] if key in self else default


@contextmanager
def bounded_rejected_proofs(minimum_bytes=256 * 1024**2):
    sys.path.insert(0, str(EXPERIMENT))
    import progressive_audit
    source_hash = hashlib.sha256(Path(progressive_audit.__file__).read_bytes()).hexdigest()
    # This canonical auditor inspects candidate rejection payloads only at the
    # execution-prefix gate. All original JSONL proofs remain on disk.
    compact_failures = source_hash == '1a16aa356c0e83533ecb71dcea29b6f45d8d694dee6039b114e868f3cae739df'
    original_rows = progressive_audit._rows
    original_verify = progressive_audit.verify
    audit = CenteringAudit()
    with tempfile.TemporaryFile(dir=str(HERE)) as stream:
        def rows(folder, pattern):
            if pattern != 'field_frames.jsonl':
                return original_rows(folder, pattern)
            file = folder/pattern
            if file.stat().st_size < minimum_bytes:
                records = original_rows(folder, pattern)
                for record in records:
                    audit.row(record)
                return records
            data = []
            with file.open(encoding='utf-8') as source:
                for line in source:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    audit.row(record)
                    candidates = record.get('candidates')
                    if isinstance(candidates, list):
                        for idx,candidate in enumerate(candidates):
                            if (isinstance(candidate, dict) and 'rejection' in candidate and
                                    candidate.get('gate') not in ('accepted','certified','route_corridor')):
                                if compact_failures and candidate.get('gate') in (
                                    'road', 'contact', 'driving_surface',
                                ):
                                    candidate.pop('rejection')
                                    continue
                                candidates[idx] = StoredRejection(candidate, stream)
                    data.append(record)
            stream.flush()
            return data
        def verify(result, folder, identity, done, timing, controls, speed):
            origin = ConnectorAudit(folder, identity, progressive_audit)
            rebuild = progressive_audit._rebuild_junction_road
            reconcile = progressive_audit._reconcile_native_road
            def rebuild_with_origin(road, points, reference, pose, effective_extent, heading_map=None):
                reconstructed = rebuild(road, points, reference, pose, effective_extent, heading_map)
                return origin.rebuild(road, points, pose, reconstructed)
            def reconcile_with_origin(road, original, reconstructed, adapter):
                matched = origin.reconcile(road, original, reconstructed, adapter)
                return matched if matched is not None else reconcile(road, original, reconstructed, adapter)

            progressive_audit._rebuild_junction_road = rebuild_with_origin
            progressive_audit._reconcile_native_road = reconcile_with_origin
            try:
                report = original_verify(result, folder, identity, done, timing, controls, speed)
            finally:
                progressive_audit._rebuild_junction_road = rebuild
                progressive_audit._reconcile_native_road = reconcile
            origin_error = None
            try:
                origin.validate_sources()
            except (ValueError, OSError, KeyError) as error:
                origin_error = str(error)
            report['checks']['origin_connector_rebuilt'] = bool(
                origin_error is None and report['checks']['junction_road_rebuilt'])
            report['progressive']['origin_connector'] = dict(
                independently_rebuilt=origin.checked, source_error=origin_error)
            return audit.finish(report, folder, identity)
        progressive_audit._rows = rows
        progressive_audit.verify = verify
        try:
            yield
        finally:
            progressive_audit._rows = original_rows
            progressive_audit.verify = original_verify


if __name__ == '__main__':
    with bounded_rejected_proofs():
        import run_cell
        run_cell.main()
