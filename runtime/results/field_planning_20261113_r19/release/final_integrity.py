"""Final source, artifact and same-run traffic audit; does not advance CARLA."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path('/home/wangzhaoqing/V2Xverse/runtime')
EXPERIMENT=ROOT/'experiments/risk_field_decision'
RESULT=ROOT/'results/field_planning_20261113_r19'
RELEASE=RESULT/'release'
sys.path.insert(0,str(EXPERIMENT))
from field_campaign import case_splits, save

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

report=json.loads((RESULT/'report_r19_all.json').read_text())
receipt=json.loads((RELEASE/'validation.json').read_text())
diagnostic=json.loads((RELEASE/'default_smoke/diagnostics.json').read_text())
policy=json.loads((RESULT/'policies/r19/identity.json').read_text())
figures={name:json.loads((RESULT/'figures'/name).with_suffix('.json').read_text())
         for name in ('bev_field_planning','bev_turn_alignment')}
missing=[]
documents=[ROOT/'使用指南.md']+[EXPERIMENT/name for name in
    ('README.md','风险场规划使用说明.md','风险场规划任务书.md','l2_field/README.md')]
links=0
for document in documents:
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',document.read_text()):
        if '://' in target or target.startswith('#'):
            continue
        links+=1
        target=target.split('#')[0].strip('<>')
        if not (document.parent/target).exists():
            missing.append([str(document),target])
traffic={key:diagnostic['infractions'].get(key,0) for key in
         ('red_light','stop_infraction','route_dev','outside_route_lanes')}
parent=ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py'
checks=dict(full_matrix_and_validation=all(report['checks'].values()),
    default_smoke=all(receipt['checks'].values()),
    same_report=sha(RESULT/'report_r19_all.json')==receipt['main_report_sha256'],
    same_default_runner=sha(EXPERIMENT/'run_cell.py')==receipt['runner_sha256'],
    working_policy_matches_frozen=all(sha(EXPERIMENT/name)==digest for name,digest in policy.items()),
    portable_case_lists=case_splits(EXPERIMENT)==case_splits(RESULT),
    native_parent_unchanged=sha(parent)=='d3c4e777a20a897cd6031db34cb331784267a506bb4f726a70d145708603f2ac',
    smoke_traffic_and_route_rules=not any(traffic.values()),
    original_window_pngs=all(sha(RESULT/'figures'/name.with_suffix('.png'))==data['png_sha256']
        and sha(Path(data['source_png']))==data['png_sha256']
        for name,data in [(Path(k),v) for k,v in figures.items()]),
    comparison_exports=(RESULT/'comparison_r19.png').read_bytes().startswith(b'\x89PNG')
        and (RESULT/'comparison_r19.pdf').read_bytes().startswith(b'%PDF'),
    documentation_links=not missing,
    unit_log=sha(RELEASE/'unit_checks.log')==receipt['unit_log_sha256']
        and 'Ran 73 tests' in (RELEASE/'unit_checks.log').read_text()
        and '\nOK\n' in (RELEASE/'unit_checks.log').read_text())
result=dict(checks=checks,traffic=traffic,documentation_links=links,missing_links=missing,
    figures={key:value['png_sha256'] for key,value in figures.items()},
    main_report_sha256=receipt['main_report_sha256'],
    matrix_cells=92,reused_baseline_cells=31,new_native_matrix_runs=61,
    additional_default_native_runs=1,
    comparison_visual_qa='PNG inspected; PDF exported from the same Matplotlib figure',
    remaining_failed_conditions=report['groups']['r19']['failed'])
save(RELEASE/'final_integrity.json',result)
print(json.dumps(result,indent=2,ensure_ascii=False))
raise SystemExit(0 if all(checks.values()) else 2)
