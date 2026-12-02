"""Offline P16 preflight on unchanged P15 RTV states, never native acceptance."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import carla
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'results/progressive_l2_20261117/trials/p15/RTV_Q08/C0/run'
sys.path.insert(0,str(ROOT/'simulation/leaderboard'))
sys.path.insert(0,str(ROOT/'experiments/risk_field_decision'))
from team_code.trustrisk import multilevel_decision as native
from team_code.trustrisk.types import TrajectoryPrediction
from variants.progressive_l2.l2_field.driving_surface import certify_driving_surface
from variants.progressive_l2.l2_field.field import OccupancyField
from variants.progressive_l2.l2_field.risk_planner import RiskSession


def rows(path):
    for line in path.open():
        try:yield json.loads(line)
        except ValueError:continue


def main():
    fields=list(rows(RUN/'field_frames.jsonl'))
    perceptions={r['context']['step']:r for r in rows(RUN/'M2_C0_perception.jsonl')}
    navigation={r['step']:r for r in rows(RUN/'M2_C0_navigation_control.jsonl')}
    controls={r['step']:r for r in rows(RUN/'M2_C0_applied_control.jsonl')}
    physics=json.loads((RUN/'M2_C0_navigation_control.identity.json').read_text())['physics']
    road=carla.Map('Town05',(RUN/'Town05_geometry.xodr').read_text())
    spec=importlib.util.spec_from_file_location('frozen_p15_preflight_lattice',str(RUN/'l2_field/lattice.py'))
    lattice=importlib.util.module_from_spec(spec);spec.loader.exec_module(lattice)
    def state(row):
        step=row['step'];perception=perceptions[step];p=perception['context']['ego_pose']
        transform=carla.Transform(carla.Location(x=p['x'],y=p['y'],z=p['z']),
            carla.Rotation(yaw=p['yaw'],pitch=p['pitch'],roll=p['roll']))
        prior=controls[step-1]['returned_controls'][0]
        actor=NS(get_transform=lambda:transform,get_world=lambda:NS(get_map=lambda:road),
            get_control=lambda:NS(**prior),get_speed_limit=lambda:row['speed_limit_mps']*3.6)
        manager=native.MultiLevelDecisionManager({'mode':'perception','max_speed':8.})
        manager._current_ego_actor=actor;manager._current_ego_speed=navigation[step]['ego_speed']
        manager._current_timestamp=row['now'];manager._progressive_execution_physics=physics
        manager._physical_predictions=[TrajectoryPrediction(**p) for p in perception['predictions']]
        manager._ego_extent=lambda:tuple(row['physical_ego_extent'])
        manager._road_validation_context=(road,transform);manager._progressive_road_reference=row['reference']
        manager._nominal_steer=navigation[step]['nominal_steer']
        manager._nominal_curvature=navigation[step]['executable_nominal_curvature']
        manager._progressive_emergency_candidate=None
        return manager,actor
    selected_checks=[];first=None
    for row in fields:
        if row['gate']!='selected':continue
        saved=next(c for c in row['candidates'] if c.get('gate')=='accepted')
        manager,actor=state(row)
        candidate=NS(path=NS(points=np.asarray(saved['geometry'])),waypoints=np.asarray(saved['xy']),
            execution_bounds=[np.asarray(p) for p in saved['execution_bounds']])
        started=time.perf_counter();proof=certify_driving_surface(manager,candidate,actor,row['ego_extent'])
        selected_checks.append(dict(step=row['step'],path=saved['path'],ok=proof['ok'],reason=proof['reason'],
            elapsed_s=time.perf_counter()-started,poses_checked=proof.get('poses_checked'),
            raw_map_queries=proof.get('actual_raw_map_queries'),failure=proof.get('failure')))
        print('SELECTED_SURFACE',row['step'],proof['ok'],proof['reason'],flush=True)
        if not proof['ok']:
            first=(row,manager,actor,proof);break
    assert first is not None,'No stored selected counterexample found'
    row,manager,actor,rejected=first
    started=time.perf_counter()
    pool=list(lattice.generate(manager,native,row['reference'],row['offset_choices'],row['speed_limit_mps']))
    assert len(pool)==len(row['candidates'])
    for (_,candidate),saved in zip(pool,row['candidates']):
        assert candidate.name==saved['path'] and candidate.command_speed==saved['speed']
        assert np.array_equal(candidate.waypoints,np.asarray(saved['xy']))
    session=RiskSession.__new__(RiskSession);session.manager=manager;session.module=native
    session._effective_extent=row['ego_extent'];session._brake_cache=None
    field=OccupancyField(row['tracks'],row['dt'])
    attempts=[];alternative=None
    ordered=sorted(range(len(pool)),key=lambda i:(row['candidates'][i]['cost'],i))
    for index in ordered:
        shift,candidate=pool[index];before=time.perf_counter()
        certificate,gate,rejection=session.certify(field,candidate,actor)
        item=dict(index=index,path=candidate.name,speed=candidate.command_speed,shift=shift,
            cost=row['candidates'][index]['cost'],gate=gate,elapsed_s=time.perf_counter()-before)
        if gate=='driving_surface':
            item.update(surface_reason=rejection['reason'],failure=rejection.get('failure'),
                raw_map_queries=rejection.get('actual_raw_map_queries'),cache_hits=rejection.get('query_cache_hits'))
        attempts.append(item)
        if certificate is not None:
            alternative=dict(index=index,path=candidate.name,speed=candidate.command_speed,shift=shift,
                cost=row['candidates'][index]['cost'],certificate=certificate)
            break
    paths=[RUN/name for name in ('field_frames.jsonl','M2_C0_perception.jsonl','M2_C0_navigation_control.jsonl',
        'M2_C0_applied_control.jsonl','M2_C0_navigation_control.identity.json','Town05_geometry.xodr','l2_field/lattice.py')]
    paths += [ROOT/'experiments/risk_field_decision/variants/progressive_l2/l2_field'/name
              for name in ('driving_surface.py','risk_planner.py')]
    paths.append(Path(__file__).resolve())
    output=dict(status='OFFLINE_P16_PREFLIGHT_NOT_NATIVE_ACCEPTANCE',
        source_run='P15_REJECTED_PARTIAL_RTV_Q08_C0',all_saved_hypotheses_preserved=True,
        first_rejected_selected_step=row['step'],first_rejected_selected_surface=rejected,
        selected_checks=selected_checks,exact_reconstructed_pool=len(pool),
        alternative=alternative,attempts=attempts,pool_replay_elapsed_s=time.perf_counter()-started,
        original_hypotheses=len(row['tracks']),native_metrics_not_rewritten=True,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope='Earliest saved selected curve rejected by new sampled Driving check, with actual frozen P15 field/own-state and same saved cost order; future closed-loop states and task success are not predicted.')
    out=Path(__file__).with_suffix('.json');out.write_text(json.dumps(output,indent=2))
    print(json.dumps(dict(first_rejected_step=row['step'],pool=len(pool),attempts=len(attempts),
        alternative=None if alternative is None else {k:alternative[k] for k in ('path','speed','shift')},
        seconds=output['pool_replay_elapsed_s'],output=str(out)),indent=2))


if __name__=='__main__':main()
