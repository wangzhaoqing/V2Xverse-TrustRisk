"""Replay archived cooperative detection boxes through the production tracker and L2 field."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path
from types import SimpleNamespace as NS

import carla
import numpy as np

from team_code.trustrisk.multilevel_decision import MultiLevelDecisionManager
from team_code.trustrisk.runtime import TrustRiskRuntime
from .field import assemble


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def cell(folder):
    manager = MultiLevelDecisionManager({'mode':'perception','prediction_start_at_zero':0,'prediction_dt':.2})
    runtime = TrustRiskRuntime({'mode':'perception'})
    streams = [records(next(folder.glob(pattern))) for pattern in
               ('risk_decisions.jsonl','*_perception.jsonl','*_speed_audit.jsonl')]
    counts = dict(frames=0, l2=0, forecasts_reproduced=0, fused_field_tracks=0,
                  with_both_source_modes=0, field_center_inside=0)
    for decision, sense, control in zip_longest(*streams):
        if None in (decision, sense, control) or not decision['step']==sense['context']['step']==control['step']:
            raise ValueError('Mismatched archive frames')
        pose = sense['context']['ego_pose']
        transform = carla.Transform(carla.Location(x=pose['x'],y=pose['y'],z=pose['z']),
                                    carla.Rotation(yaw=pose['yaw'],pitch=pose['pitch'],roll=pose['roll']))
        ego = NS(get_transform=lambda:transform)
        incoming = sense['inputs']
        preds = runtime.get_predictions(ego, sense['timestamp'], **incoming)
        expected = {p['track_id']:p for p in sense['predictions']}
        if {p.track_id for p in preds} != set(expected) or any(
                not np.allclose(p.positions,expected[p.track_id]['positions'],atol=3e-4)
                or not np.allclose(p.sigma,expected[p.track_id]['sigma'],atol=3e-4) for p in preds):
            raise ValueError('Cooperative tracker replay mismatch at '+str(decision['step']))
        counts['frames'] += 1
        counts['forecasts_reproduced'] += len(preds)
        if decision['level'] != 2:
            continue
        manager._physical_predictions = preds
        manager._current_timestamp = decision['now']
        manager._current_ego_speed = control['ego_speed']
        manager._current_ego_actor = ego
        points = manager._planner_to_trustrisk(np.asarray(control['input_waypoints']))
        # The historical record retained the ROI-filtered single-source modes and the executed
        # centerline. Alternative controls and their fast/slow bounds cannot be reconstructed here.
        local = NS(cloud=NS(for_ego=lambda *args:NS(modes=decision['modes'])),origin=None,yaw=None)
        age = decision['now'] - decision['stamps'].get('rsu',decision['now'])
        field = assemble(manager,local,points,runtime.future_dt,len(points),max(0.,age),runtime.tracker)
        knots = (np.arange(len(points))+1.)*runtime.future_dt
        potential = field.query(points[:,0],points[:,1],knots)
        if not np.isfinite(potential).all() or np.any((potential<0.)|(potential>1.)):
            raise ValueError('Invalid replayed potential')
        counts['l2'] += 1
        counts['fused_field_tracks'] += len(preds)
        counts['with_both_source_modes'] += {'ego','rsu'} <= {t['source'] for t in field.tracks}
        counts['field_center_inside'] += int(np.max(potential) >= 1.)
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    cells={}
    for path in sorted(args.archive.glob('*/risk_decisions.jsonl')):
        cells[path.parent.name]=cell(path.parent)
    if not cells:
        parser.error('No historical cells')
    totals={key:sum(r[key] for r in cells.values()) for key in next(iter(cells.values()))}
    args.out.write_text(json.dumps(dict(cells=cells,totals=totals),indent=2))
    print(len(cells),totals)


if __name__=='__main__':
    main()
