"""Read-only L3 cause audit from same-step native decision evidence.

An absent short-horizon emergency trigger does not prove safety: the native
occlusion veto and every execution certificate remain separate requirements.
This module never changes decisions or labels a live run successful.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from audit_interaction_levels import finite, imminent, eligible_wait
from inspect_live_motion import rows


def inspect(trial):
    levels = {r['step']: r for r in rows(trial/'level_transitions.jsonl')}
    controls = {r['step']: r for r in rows(trial/'M2_C0_speed_audit.jsonl')}
    observed = []
    for frame in rows(trial/'field_frames.jsonl'):
        step = frame['step']
        row = levels.get(step)
        if not row or row['raw_level'] != 3 or step not in controls:
            continue
        evidence = row['evidence']
        selected = evidence['selected']
        speed = evidence['episode_input']['speed']
        cert = frame.get('emergency_candidate') or {}
        backup = cert.get('backup_control') or {}
        fresh = bool(evidence['dual_fresh'] and evidence['session_batch'] == [step, 2])
        bounds = cert.get('execution_bounds_road', [])
        checks = dict(
            fresh=fresh,
            standstill=finite(speed) and abs(speed) <= .1,
            zero_command=selected['command_speed'] == 0.,
            no_immediate_actor_trigger=not imminent(evidence),
            field_built=bool(frame.get('field_built')),
            no_field_error=not bool(frame.get('error')),
            no_native_veto=not bool(frame.get('native_emergency_veto')),
            same_backup_control=bool(backup) and backup == selected['backup_control'],
            full_brake=backup.get('throttle') == 0. and backup.get('brake') == 1.,
            valid_steer=finite(backup.get('steer')) and abs(backup['steer']) <= 1.,
            prefix_current=cert.get('execution_prefix', {}).get('own_state', {}).get('step') == step,
            execution_bounds=len(bounds) == 2 and all(b.get('ok') is True for b in bounds),
            collision_free=selected['metrics']['collision_free'] is True,
            hard_safe=selected['metrics']['hard_safe'] is True)
        for name in ('contact', 'road', 'nominal_road', 'driving_surface',
                     'execution_prefix', 'route_corridor'):
            checks[name] = cert.get(name, {}).get('ok') is True
        derived = all(checks.values())
        reference = eligible_wait(evidence, frame, step, fresh)
        if derived != reference:
            raise ValueError('Diagnostic eligibility disagrees at step %s' % step)
        control = controls[step]
        observed.append(dict(
            step=step, sim_s=row['now'], raw_level=row['raw_level'], level=row['level'],
            speed_mps=speed, immediate_actor_trigger=imminent(evidence),
            native_veto=frame.get('native_emergency_veto'),
            failed_wait_requirements=[k for k, v in checks.items() if not v],
            eligible_wait=derived, recorded_eligible=row['certified_wait_eligible'],
            wait_confirmation_reached=row['safe_stopped_hold'],
            returned_control=control['returned_control'],
            control_mode=control['decision'].get('control_mode'),
            certificate_reasons={k: cert.get(k, {}).get('reason') for k in
                ('contact', 'road', 'execution_prefix', 'route_corridor')}))
    return dict(at=datetime.now().astimezone().isoformat(), trial=str(trial),
        raw_l3_decisions=len(observed),
        failed_requirement_counts=dict(Counter(k for r in observed for k in r['failed_wait_requirements'])),
        rows=observed,
        scope='Complete same-step recorded prefix only; criteria mirror the frozen wait policy. '
              'Counts are decisions, not episodes. No immediate actor trigger does not override '
              'occlusion, missing certificates, or prove the stop unnecessary. No native outcome inferred.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = inspect(args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))
