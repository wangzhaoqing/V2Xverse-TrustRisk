"""Match each controller decision against its displayed level and simulated clock."""
import argparse
import hashlib
import json
from pathlib import Path

from level_clearance_v2 import ClearanceLatch, CLEAR_SECONDS, MAX_OBSERVATION_GAP, VERSION


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def switches(sequence):
    exits = [i for i in range(1, len(sequence))
             if sequence[i-1][1] == 2 and sequence[i][1] == 0]
    brief = 0
    for i in exits:
        for ts, level in sequence[i+1:]:
            if ts - sequence[i][0] >= CLEAR_SECONDS:
                break
            if level >= 2:
                brief += 1
                break
    return dict(direct_l2_l0=len(exits), reentry_l2_or_l3_within_3s=brief)


def audit(trial):
    hud = {r['step']:(r['scene'][1],r['level'],r.get('temporal_state'), r.get('riskfield_active'))
           for r in records(trial/'decision_hud.jsonl') if r.get('scene')}
    samples = [dict(step=r['step'], level=r['decision']['level'])
               for r in records(trial/'M2_C0_speed_audit.jsonl')]
    if not samples or any(r['step'] not in hud for r in samples):
        raise ValueError('Missing same-step HUD/control evidence')
    if any(a['step']>=b['step'] for a,b in zip(samples,samples[1:])):
        raise ValueError('Control decision steps are not strictly increasing')
    clock = [hud[r['step']][0] for r in samples]
    levels = [r['level'] for r in samples]
    observed = list(zip(clock, levels))
    mismatch = sum(hud[r['step']][1]!=r['level'] for r in samples)
    options=json.loads((trial/'runtime_options.json').read_text())
    enabled = options['level_persistence']
    out = dict(case=trial.parents[1].name, enabled=enabled, decisions=len(levels),
               hud_control_mismatches=mismatch, observed=switches(observed))
    trace = trial/'level_transitions.jsonl'
    out['v2_compliance'] = 'not_enabled' if not enabled else 'trace_missing'
    if not enabled:
        # Permissive replay assumes every L0 decision meets the additional
        # safety predicates. It isolates hysteresis without simulating control.
        state = ClearanceLatch()
        replay = [(t,state.update(t,level,level==0)[0]) for t,level in observed]
        out['open_loop_assuming_all_l0_clear'] = switches(replay)
    elif trace.exists():
        raw = list(records(trace))
        by_step = {r['step']:r for r in raw if 'step' in r and r.get('version')==VERSION}
        versions = sorted({r.get('version','unknown') for r in raw})
        out['trace_versions'] = versions
        if versions != [VERSION]:
            out['v2_compliance'] = 'different_policy'
            return out
        expected_hash=hashlib.sha256(Path(__file__).with_name('level_clearance_v2.py').read_bytes()).hexdigest()
        staged_hash=hashlib.sha256((trial/'level_persistence.py').read_bytes()).hexdigest()
        out['v2_policy_hash_verified'] = (staged_hash==expected_hash==options.get('level_policy_sha256'))
        clear_from = previous = None
        armed = False
        violations = held_count = held_with_visible_field = 0
        checked = 0
        for item in samples:
            step = item['step']
            if step not in by_step:
                continue
            row=by_step[step]
            checked+=1
            time=row['now']
            if previous is not None and not 0<=time-previous<=MAX_OBSERVATION_GAP:
                clear_from=None
            previous=time
            raw_level=row['raw_level']
            if raw_level>=2:
                armed=True
            if raw_level==0 and row['normal_safe'] and row['dual_observation_current']:
                if clear_from is None:
                    clear_from=time
            else:
                clear_from=None
            eligible_release = (armed and clear_from is not None and
                                time-clear_from>=CLEAR_SECONDS-1e-7)
            if eligible_release:
                armed=False
                clear_from=None
            required_level = max(2,raw_level) if armed else raw_level
            wrong_release=(row['level'] != required_level or
                           (row['transition']=='continuous_clear_release') != eligible_release)
            if row.get('field_handoff_held'):
                held_count+=1
                held_with_visible_field+=bool(hud[step][3])
            violations+=int(wrong_release or hud[step][2]!=row or hud[step][1]!=row['level']
                            or (row['raw_level']==3 and row['level']!=3))
        verified=(len(raw)==len(samples)==checked and len(by_step)==len(raw)
                  and out['v2_policy_hash_verified'] and not mismatch and not violations and held_count==held_with_visible_field)
        out.update(v2_compliance='verified' if verified else 'failed',
                   candidate_decisions_checked=checked, field_handoff_held_decisions=held_count,
                   field_handoff_visible_on_same_frame=held_with_visible_field, missing_trace=len(samples)-checked,
                   native_release_hud_or_emergency_violations=violations)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cases=[audit(args.root/j['case']/'P26/attempt_1')
           for j in json.loads((args.root/'plan.json').read_text())
           if (args.root/j['case']/'P26/attempt_1/result.json').exists()]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(cases=cases),indent=2)+'\n')
