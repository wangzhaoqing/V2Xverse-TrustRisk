"""Compare recovery ordering at recorded pre-stop snapshots without ticking CARLA."""

import json
from collections import Counter
from pathlib import Path
import re
from subprocess import check_output

from policy.l2_field.terminal_centering import centering_cost, recovery_reference


HERE = Path(__file__).resolve().parent
CELL = HERE / 'cells/RTV_Q01/C0/P26_attempt_1'
STEPS = (340, 360, 660)
STEP = re.compile(rb'"step":(\d+),"now":')


def inspect(row):
    previous = next(item for item in row['candidates'] if item['gate']=='accepted')
    assert previous['corridor']['terminal_centering_cost']==0.
    assert recovery_reference(row) is None
    # Reuse the exact near-centre cost to see what the existing terminal
    # restriction excluded. Every previously rejected path keeps its result.
    reference = recovery_reference(dict(row, published_reference=row['published_reference'][:2]))
    assert reference is not None
    candidates = [item for item in row['candidates'] if item['gate'] in ('ranked','accepted','certified')]
    selected = min(candidates,key=lambda item: item['cost']+centering_cost(reference,item['xy']))
    return dict(step=row['step'],original_level=row['original_level'],alignment=row['nominal_alignment'],
        observed_path=previous['path'], observed_centering_cost=centering_cost(reference,previous['xy']),
        proposed_path=selected['path'], proposed_original_gate=selected['gate'],
        proposed_centering_cost=centering_cost(reference,selected['xy']))


def terminal_witness():
    endpoint = json.loads((CELL/'M2_C0_scene_end.json').read_text())
    row = json.loads(check_output(['tail','-n','1',str(CELL/'field_frames.jsonl')]))
    final = endpoint['final_scene']
    gates = Counter(item['gate'] for item in row['candidates'])
    prefix_failures = [item['rejection'] for item in row['candidates'] if item['gate']=='execution_prefix']
    return dict(step=row['step'], final_ego_s_m=final['ego_s'], final_lateral_error_m=final['ego_error_m'],
        target_completed=final['target_path_completed'], collision_events=endpoint['collision_events'],
        final_alignment=row['nominal_alignment'], candidate_gates=dict(gates),
        prefix_road_rejections=sum(not proof['road']['ok'] for proof in prefix_failures),
        prefix_contact_rejections=sum(not proof['contact']['ok'] for proof in prefix_failures),
        prefix_roi_rejections=sum(not proof['roi_support']['ok'] for proof in prefix_failures),
        example_failed_prefix_query=prefix_failures[0]['road']['failure'])


def main():
    result = []
    with (CELL/'field_frames.jsonl').open('rb') as source:
        for line in source:
            match = STEP.search(line)
            if match and int(match[1]) in STEPS:
                result.append(inspect(json.loads(line)))
                if len(result)==len(STEPS):
                    break
    assert [row['step'] for row in result]==list(STEPS)
    output = dict(source=str(CELL.relative_to(HERE)), scope='Archived pre-stop ranking witness. Newly preferred paths require the original native safety checks.',
        observations=result)
    if (CELL/'M2_C0_scene_end.json').is_file():
        output['native_terminal']=terminal_witness()
    path = HERE/'rtv_q01_recovery_witness.json'
    path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
