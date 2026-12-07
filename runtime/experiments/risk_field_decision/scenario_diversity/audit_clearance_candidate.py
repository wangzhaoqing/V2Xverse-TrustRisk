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
    if (trial/'kinodynamic_manifest.json').is_file():
        from audit_native_joint_control import audit as audit_native
        return audit_native(trial)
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
    out['l3_entries'] = sum(level == 3 and (i == 0 or levels[i-1] != 3)
                            for i, level in enumerate(levels))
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
        versions = sorted({r.get('version','unknown') for r in raw})
        out['trace_versions'] = versions
        if versions == ['L2_INTERACTION_EPISODE_V4']:
            from audit_interaction_levels import audit as audit_interaction
            return audit_interaction(trial,raw,samples,hud,options,out)
        policies = {
            VERSION: Path(__file__).with_name('level_clearance_v2.py'),
            'L2_CONTINUOUS_SEARCH_V3': Path(__file__).resolve().parent.parent /
                                    'candidates/continuous_l2/level_persistence.py'}
        if len(versions)!=1 or versions[0] not in policies:
            out['v2_compliance'] = 'different_policy'
            return out
        version = versions[0]
        by_step = {r['step']:r for r in raw if 'step' in r and r.get('version')==version}
        expected_hash=hashlib.sha256(policies[version].read_bytes()).hexdigest()
        staged_hash=hashlib.sha256((trial/'level_persistence.py').read_bytes()).hexdigest()
        out['v2_policy_hash_verified'] = (staged_hash==expected_hash==options.get('level_policy_sha256'))
        clear_from = previous = None
        armed = False
        violations = held_count = held_with_visible_field = 0
        checked = requests = requested_built = request_failures = 0
        previous_request = False
        for item in samples:
            step = item['step']
            if step not in by_step:
                continue
            row=by_step[step]
            checked+=1
            time=row['now']
            if previous is not None and not 0<=time-previous<=MAX_OBSERVATION_GAP:
                clear_from=None
                previous_request=False
            previous=time
            if version == 'L2_CONTINUOUS_SEARCH_V3':
                if previous_request and row['level']==2 and row['dual_observation_current']:
                    requested_built += bool(hud[step][3])
                    request_failures += int(not hud[step][3])
                previous_request = bool(row.get('continuous_field_search_armed'))
                requests += int(previous_request)
                request_failures += int(previous_request != (row['level']==2 and row['raw_level']<2))
                request_failures += int(armed and row['normal_safe'] and not row['field_handoff_checked'])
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
                  and out['v2_policy_hash_verified'] and not mismatch and not violations and not request_failures and held_count==held_with_visible_field)
        out.update(v2_compliance='verified' if verified else 'failed',
                   candidate_decisions_checked=checked, field_handoff_held_decisions=held_count,
                   field_handoff_visible_on_same_frame=held_with_visible_field, missing_trace=len(samples)-checked,
                   native_release_hud_or_emergency_violations=violations,
                   continuous_search_requests=requests,continuous_search_built_next=requested_built,
                   continuous_search_failures=request_failures)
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
