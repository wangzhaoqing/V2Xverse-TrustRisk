"""Rebuild the minimum prior whole-body bound for archived P22 RTV failures."""
import hashlib
import json
import math
import re
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'p22_m2_paired_20261126'
P22 = HERE.parent/'progressive_l2_20261117'/'policies'/'p22'
sys.path.insert(0, str(P22))
from l2_field import tracking


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def decision_proof(filename, step):
    token = re.compile(r'"step"\s*:\s*{}(?:,|\s*}})'.format(step))
    with filename.open() as file:
        for line in file:
            if not token.search(line):
                continue
            row = json.loads(line)
            if row['step'] != step:
                continue
            if row['gate'] == 'selected':
                chosen = row['candidates'][row['selected_candidate_index']]
                assert chosen['gate']=='accepted' and chosen['path']==row['final']
            elif row['gate'] == 'handoff':
                chosen = row['handoff']['candidate']
            else:
                assert row['gate']=='field_emergency'
                chosen = row['emergency_candidate']
            return {key: chosen[key] for key in ('xy', 'execution_bounds', 'geometry')}
    raise RuntimeError('Missing exact decision step {}'.format(step))


def outside(previous, elapsed, corners, extent):
    hull = tracking._tube(previous, elapsed, extent)
    return max(tracking._outside_distance(corner, hull) for corner in corners)


def minimum_bound(previous, elapsed, corners, physical, allowance):
    low, high = 0., .25
    assert outside(previous, elapsed, corners, physical+high) <= allowance
    for _ in range(38):
        candidate = (low+high)/2.
        if outside(previous, elapsed, corners, physical+candidate) > allowance:
            low = candidate
        else:
            high = candidate
    return high


def main():
    source = BASE/'paired_tracking_tube_triage.json'
    rows = []
    for case in json.loads(source.read_text())['cases']:
        folder = BASE/case['source']
        assert file_sha(folder/'field_audit.json')==case['field_audit_sha256']
        for defect in case['defects']:
            previous = decision_proof(folder/'field_frames.jsonl', defect['step'])
            for violation in defect['violations']:
                corners = np.asarray(violation['actual_corners_local'])
                elapsed = min(violation['elapsed_s'],.2)
                old = np.asarray(violation['effective_extent'])
                prior = violation['bound_at_decision_m']
                physical = old-prior
                observed = outside(previous,elapsed,corners,old)
                assert abs(observed-violation['outside_m']) < 1e-8
                required = minimum_bound(previous,elapsed,corners,physical,1e-8)
                rows.append(dict(case=case['case'],condition=case['condition'],gate=defect['gate'],
                    source=case['source'],decision_step=defect['step'], decision_frame=violation['decision_frame'],
                    sample_frame=violation['actual_frame'],actual_corners_local=corners.tolist(),
                    recorded_bound_m=prior,old_outside_m=observed, minimum_containment_bound_m=required,
                    elapsed_s=elapsed,physical_extent=physical.tolist()))
    assert {row['gate'] for row in rows}=={'selected','field_emergency','handoff'}
    needed = max(row['minimum_containment_bound_m'] for row in rows)
    floor = math.ceil((needed+tracking.NUMERIC_ALLOWANCE_M)*100.)/100.
    result = dict(schema='P22_RTV_FUTURE_TRACKING_CALIBRATION_V1', status='DEVELOPMENT_WITNESS_ONLY',
        source_receipt=str(source.relative_to(HERE.parents[1])),source_sha256=file_sha(source),
        staged_tracking_sha256=file_sha(P22/'l2_field/tracking.py'),
        minimum_bound_m=needed, candidate_bootstrap_bound_m=floor,
        existing_calibration_allowance_m=tracking.NUMERIC_ALLOWANCE_M,native_audit_allowance_m=.001,
        calibration_rule='Round up to centimetres after adding the existing 10 mm calibration allowance',
        sample_count=len(rows), witnessed=rows)
    (HERE/'rtv_bootstrap_witness.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in rows:
        print(row['case'],row['condition'],row['sample_frame'],row['old_outside_m'],row['minimum_containment_bound_m'])
    print('minimum',needed,'fixed future floor',floor)


if __name__=='__main__':
    main()
