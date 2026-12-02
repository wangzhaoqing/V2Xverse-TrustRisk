"""Read actual evaluator output and align risk decisions with returned controls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pedestrian_matches(decisions, controls, scene):
    """Offline diagnostic only. Compare delivered local modes with the scene walker."""
    by_frame = {r['frame']: r for r in scene}
    if not scene or not scene[0]['target']['type_id'].startswith('walker.'):
        return None
    matches = {'ego': [], 'rsu': []}
    for r in decisions:
        frame = controls[r['step']]['frame']
        sample = by_frame[frame]
        pose = sample['ego']['transform']
        yaw = np.deg2rad(pose['yaw'])
        delta = np.array([sample['target'][k]-pose[k] for k in ('x','y')])
        target = delta.dot([[-np.sin(yaw),np.cos(yaw)],[np.cos(yaw),np.sin(yaw)]])
        for source, hits in matches.items():
            distances = [np.linalg.norm(target-m['xy']) for m in r['modes']
                         if m['source']==source and m['label']==1]
            if distances and min(distances)<=1.5:
                hits.append((r['step'], sample['active']))
    return {s: dict(frames=len(h), active_frames=sum(bool(active) for _,active in h),
                    first_step=h[0][0] if h else None) for s,h in matches.items()}


def summarize(folder):
    folder = Path(folder).resolve()
    proc = read(folder/'evaluator_process.json')
    dev = (folder/'development_identity.json').exists()
    identity = read(folder/'development_identity.json') if dev else {}
    inputs = list(folder.glob('M2_C?_timing.jsonl'))
    if len(inputs) != 1:
        raise ValueError('Expected one M2 timing stream')
    prefix = inputs[0].name.split('_timing')[0]
    label = lambda s: folder/(prefix + '_' + s + '.jsonl')
    # Historical runs retain copies of their native records after relocation.
    sources = sorted(folder.glob('evaluator_diagnostic_*.json'))
    if dev or not sources:
        sources = sorted(Path(proc['result_root']).rglob('results.json'))
    records = [r for f in sources for r in read(f)['_checkpoint']['records']]
    if len(records) != 1:
        raise ValueError('Expected one native route record, found {}'.format(len(records)))
    record = records[0]
    controls = rows(label('applied_control'))
    timing = rows(inputs[0])
    done = [r for r in timing if r['state']=='INFERENCE_COMPLETED']
    speed = rows(label('speed_audit'))
    scene = rows(label('scene'))
    released = [r for r in scene if not r['staging']]
    checks = dict(evaluator_exit=proc.get('returncode')==0,
                  method_inputs_and_controls=bool(done) and
                  [r['step'] for r in done] == [r['step'] for r in controls if r['computed_provider']=='METHOD'],
                  native_route_record=bool(record.get('scores')))
    result = dict(variant=identity.get('variant','M2'), case=read(folder/'site.json')['candidate_id'],
                  condition=prefix.split('_')[1], site_sha256=digest(folder/'site.json'),
                  route_sha256=digest(folder/'navigation_route.json'), model_hashes=sorted(
                      {r['sha256'] for r in rows(label('model_loads'))}),
                  native_status=record['status'], route_pct=record['scores']['score_route'],
                  collisions={k: len(record['infractions'][k]) for k in
                      ('collisions_pedestrian','collisions_vehicle','collisions_layout')},
                  game_s=record['meta']['duration_game'], wall_s=record['meta']['duration_system'],
                  stationary_after_staging_s=round(sum(r['ego']['speed']<.15 for r in released)*.05,2),
                  overlap_frames=sum(bool(r['sampled_obb_overlap']) for r in scene),
                  decisions=len(done), control_frames=len(controls), checks=checks)
    if not dev:
        checks['frozen_runtime_checks'] = all(read(folder/'runtime_checks.json')['checks'].values())
        return result
    if identity.get('variant') == 'M2+L2CooperativeField':
        if identity.get('contract')=='field_continuous_collision_v1':
            from progressive_audit import verify
            return verify(result,folder,identity,done,timing,controls,speed)
        from l2_field.audit import verify
        return verify(result, folder, identity, done, timing, controls, speed)
    research = rows(folder/'risk_decisions.jsonl')
    steps = [r['step'] for r in research]
    controls_by_step = {r['step']: r for r in controls}
    speed_by_step = {r['step']: r for r in speed}
    nav = {r['step']: r for r in rows(label('navigation_control'))}
    changed = [r for r in research if r['initial']!=r['final'] and r['proposed']==r['final']
               and r['proposed']!=r['initial']]
    audits = [dict(step=r['step'], initial=r['initial'], final=r['final'], action=r['action'],
                   command_mps=r['speed'], provider=controls_by_step[r['step']]['provider'],
                   returned=controls_by_step[r['step']]['returned_controls'][0]) for r in changed]
    def control_matches(step):
        control = controls_by_step[step]
        if control['provider'] != 'METHOD':
            return True
        sent = control['returned_controls'][0]
        return all(abs(sent[key]-nav[step][field])<1e-5 for key, field in
                   [('steer','applied_steer'),('throttle','throttle'),('brake','brake')])
    expected_delay = 0. if prefix.endswith('C0') else .4
    packets = {r['step']: r for r in timing if r['state']=='DELIVERED'}
    rsu_steps = {r['step']: r for r in research if 'rsu' in r['stamps']}
    checks.update(measured_rsu_timing=bool(rsu_steps) and set(rsu_steps)==set(packets)
                  and all(abs(r['stamps']['rsu']-packets[s]['sensors'][0]['source_time'])<1e-5
                      and r['now']-r['stamps']['rsu']>=expected_delay-1e-5 for s,r in rsu_steps.items()),
                  applied_control_matches_navigation=all(control_matches(s) for s in steps),
                  active_agent_files=all(digest(folder/k)==h for k,h in identity['sha256'].items()),
                  actual_agent_script=proc['command'][1]==str(folder/'eval_research.sh'),
                  decision_steps=bool(steps) and steps==[r['step'] for r in done] and len(set(steps))==len(steps),
                  speed_and_level_match=all(abs(speed_by_step[r['step']]['command_speed_mps']-r['speed'])<1e-4
                      and r['level']==speed_by_step[r['step']]['decision']['level'] for r in research),
                  navigation_longitudinal=all(nav[s]['longitudinal_unchanged'] for s in steps),
                  dual_source_inputs=any({'ego','rsu'}==set(r['stamps']) for r in research),
                  safety_branch_protected=all(r['proposed']==r['initial'] for r in research if r['initial_level']==3))
    result['research'] = dict(dual_packets=sum(len(r['stamps'])==2 for r in research),
                 dual_local_modes=sum({'ego','rsu'}=={m['source'] for m in r['modes']} for r in research),
                 corroborated_stationary_frames=sum(any(m.get('corroborated_stationary') for m in r['modes'])
                                                   for r in research),
                 measured_box_frames=sum(any(m.get('box') for m in r['modes']) for r in research),
                 final_level_changes=sum(r['level']!=r['initial_level'] for r in research),
                 associated_modes_frames=sum(any('+' in m['object'] for m in r['modes']) for r in research),
                 risk_scored_frames=sum(bool(r['scored']) for r in research),
                 alternative_comparisons=sum(len(r['scored'])>1 for r in research),
                 changed_and_applied=sum(r['provider']=='METHOD' for r in audits), changes=audits,
                 actions=dict(Counter(r['action'] for r in research)),
                 sensor_ms_p95=float(np.percentile([r['sensor_ms'] for r in research],95)),
                 policy_ms_p95=float(np.percentile([r['policy_ms'] for r in research],95)))
    result['local_walker_matches_1p5m'] = pedestrian_matches(research,controls_by_step,scene)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('baseline', type=Path)
    p.add_argument('research', type=Path)
    args = p.parse_args()
    a,b = summarize(args.baseline),summarize(args.research)
    if any(a[k]!=b[k] for k in ('case','condition','site_sha256','route_sha256','model_hashes')):
        raise ValueError('Comparison needs matched case, condition, route and model files')
    if not all(a['checks'].values()) or not all(b['checks'].values()):
        raise ValueError('Incomplete execution evidence')
    print(json.dumps(dict(baseline=a,research=b), indent=2))


if __name__ == '__main__':
    main()
