"""Read-only planner/control diagnostics; no success inference from live logs."""
import argparse
from collections import Counter
import json
from pathlib import Path


def rows(path):
    if not path.exists():return
    with path.open() as stream:
        for line in stream:
            if not line.endswith('\n'):break
            yield json.loads(line)


def inspect(trial):
    controls={r['step']:r for r in rows(trial/'M2_C0_speed_audit.jsonl')}
    report=[]
    for frame in rows(trial/'field_frames.jsonl'):
        step=frame['step']
        if step not in controls or not frame.get('field_built'):continue
        control=controls[step]
        selected=next((c for c in frame.get('candidates',[]) if c.get('gate')=='accepted'),None)
        # Ranked candidates have not necessarily been certified. Do not label
        # them safe alternatives or unsafe rejections without their gate.
        gates=Counter((round(c.get('speed',0.),3),c.get('gate')) for c in frame.get('candidates',[]))
        faster=[]
        if selected is not None:
            faster=sorted((c for c in frame['candidates'] if c.get('speed',0.)>selected['speed']+.001),key=lambda c:c.get('cost',float('inf')))[:5]
        fields=('path','speed','shift','gate','cost','progress_m','mean','peak')
        def compact(c):
            if c is None:return None
            value={k:c.get(k) for k in fields}
            rejection=c.get('rejection') or {}
            value['rejection_reasons']={k:v.get('reason') for k,v in rejection.items() if isinstance(v,dict) and v.get('reason')}
            return value
        own=frame.get('prefix_roi_seed',{}).get('own_state',{})
        report.append(dict(step=step,sim_s=frame.get('now'),gate=frame.get('gate'),plan_ms=frame.get('plan_ms'),
            speed_mps=control['ego_speed'],command=control['returned_control'],selected=compact(selected),
            own_pose=own.get('actor_transform'),faster_ranked_examples=[compact(c) for c in faster],
            speed_gate_counts=[dict(speed=s,gate=g,count=n) for (s,g),n in sorted(gates.items())]))
    return dict(trial=str(trial),native_terminal_present=(trial/'result.json').exists(),decisions=report,
        scope='Observed completed field/control records only. Ranked-but-unchecked candidates are neither proven safe nor proven unsafe; no live outcome counted.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('trial',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    report=inspect(args.trial);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for r in report['decisions'][-4:]:
        print(json.dumps({k:r[k] for k in ('step','sim_s','gate','plan_ms','speed_mps','selected','faster_ranked_examples')}))
