"""Audit an immutable completed telemetry prefix, never a native outcome."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from audit_interaction_levels import Checker,expected_dependencies
from inspect_live_motion import rows


def inspect(trial):
    trace={r['step']:r for r in rows(trial/'level_transitions.jsonl')}
    controls={r['step']:r for r in rows(trial/'M2_C0_speed_audit.jsonl')}
    hud={r['step']:(r['scene'][1],r['level'],r.get('temporal_state'),r.get('riskfield_active'))
        for r in rows(trial/'decision_hud.jsonl') if r.get('scene')}
    checker=Checker(json.loads((trial/'navigation_route.json').read_text())['route'])
    checked=[]
    for frame in rows(trial/'field_frames.jsonl'):
        step=frame['step']
        if step not in trace or step not in controls or step not in hud:continue
        checker.check(trace[step],frame,controls[step],hud[step]);checked.append(step)
    identity=json.loads((trial/'candidate_identity.json').read_text())
    hashes=expected_dependencies(identity)
    verified=all((trial/n).is_file() and hashlib.sha256((trial/n).read_bytes()).hexdigest()==h
        ==identity['staged_sha256'].get(n)==identity['policy_hashes'].get(n) for n,h in hashes.items())
    contiguous=checked==sorted(checked) and len(set(checked))==len(checked)
    if checked:contiguous=contiguous and set(checked)=={s for s in trace if s<=max(checked)}
    return dict(at=datetime.now().astimezone().isoformat(),trial=str(trial),checked_decisions=checker.count,
        through_step=max(checked,default=None),through_sim_s=trace[max(checked)]['now'] if checked else None,
        level_counts=dict(Counter(trace[s]['level'] for s in checked)),wait_decisions=checker.waits,
        releases=checker.releases,violations=checker.errors,contiguous_prefix=contiguous,dependency_hashes_verified=verified,
        scope='Completed common-step telemetry prefix of live run. Partial newest writes omitted; never terminal, safety-pass, or full-trial acceptance evidence.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('trial',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
    result=inspect(args.trial);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
