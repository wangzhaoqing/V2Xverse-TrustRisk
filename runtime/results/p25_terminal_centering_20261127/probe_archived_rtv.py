"""Check the proposed soft centering term on pre-stop P24 trajectory records."""

import json
from pathlib import Path
import re

from math import isclose

from centering_audit import CenteringAudit, independent_cost, independent_polyline
from policy.l2_field.terminal_centering import centering_cost, recovery_reference


HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parent / 'p24_tracking_envelope_20261127' /
          'cells/RTV_Q08/C1/P24_attempt_1/field_frames.jsonl')
STEPS = {512, 524, 540, 556, 580}


def main():
    evidence = []
    with SOURCE.open('rb') as source:
        for line in source:
            match = re.search(rb'"step":(\d+),"now":', line)
            if not match:
                continue
            step = int(match.group(1))
            if step > max(STEPS):
                break
            if step not in STEPS:
                continue
            frame = json.loads(line)
            reference = recovery_reference(frame)
            assert reference is not None
            assert recovery_reference(dict(frame, active_owned=False)) is None
            assert recovery_reference(dict(frame, original_level=2)) is None
            independent_reference = independent_polyline(frame)
            amended_candidates = []
            rows = []
            for row in frame['candidates']:
                adjustment = centering_cost(reference, row['xy'])
                rebuilt = independent_cost(independent_reference, row['xy'])
                assert isclose(adjustment, rebuilt, rel_tol=1e-9, abs_tol=1e-9)
                cost = row['corridor']['cost']
                amended_candidates.append(dict(row, corridor=dict(row['corridor'], spatial_preference_cost=cost,
                    terminal_centering_cost=adjustment, cost=cost+adjustment)))
                if row['gate'] in ('accepted', 'ranked', 'certified'):
                    rows.append(dict(path=row['path'], original_gate=row['gate'], base_cost=row['cost'],
                        centering_cost=adjustment, combined_cost=row['cost']+adjustment))
            previous = next(row for row in rows if row['original_gate']=='accepted')
            preferred = min(rows, key=lambda row: row['combined_cost'])
            evidence.append(dict(step=step, p24_selected=previous, proposed_first=preferred))
            audit = CenteringAudit()
            amended = dict(frame, candidates=amended_candidates)
            audit.row(amended)
            assert audit.first_mismatch is None and audit.enabled_frames == 1
            amended_candidates[0]['corridor']['terminal_centering_cost'] += .1
            audit.row(amended)
            assert audit.first_mismatch == step
    assert {item['step'] for item in evidence} == STEPS
    for item in evidence:
        if item['step'] in (540, 556, 580):
            assert '_d6.0' in item['proposed_first']['path']
            assert item['proposed_first']['centering_cost'] < item['p24_selected']['centering_cost']
    report = dict(scope='Offline ordering witness. Previously unexamined paths still require all native certificates.',
                  source=str(SOURCE.relative_to(HERE.parent)), observations=evidence)
    (HERE / 'offline_rtv_ordering.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
