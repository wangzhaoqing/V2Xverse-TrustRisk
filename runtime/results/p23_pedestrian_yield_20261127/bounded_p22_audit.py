"""Bound audit memory without changing the frozen planner, checks, or evidence."""
from contextlib import contextmanager
import json
from pathlib import Path
import pickle
import sys
import tempfile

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
    original_rows = progressive_audit._rows
    with tempfile.TemporaryFile(dir=str(HERE)) as stream:
        def rows(folder, pattern):
            if pattern != 'field_frames.jsonl':
                return original_rows(folder, pattern)
            file = folder/pattern
            if file.stat().st_size < minimum_bytes:
                return original_rows(folder, pattern)
            data = []
            with file.open(encoding='utf-8') as source:
                for line in source:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    candidates = record.get('candidates')
                    if isinstance(candidates, list):
                        for idx,candidate in enumerate(candidates):
                            if (isinstance(candidate, dict) and 'rejection' in candidate and
                                    candidate.get('gate') not in ('accepted','certified','route_corridor')):
                                candidates[idx] = StoredRejection(candidate, stream)
                    data.append(record)
            stream.flush()
            return data
        progressive_audit._rows = rows
        try:
            yield
        finally:
            progressive_audit._rows = original_rows


if __name__ == '__main__':
    with bounded_rejected_proofs():
        import run_cell
        run_cell.main()
