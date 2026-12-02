"""Verify all declared evidence and installed files before marking this task complete."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import carla

ROOT=Path('/home/wangzhaoqing/V2Xverse/runtime')
HERE=Path(__file__).resolve().parent
EXPERIMENT=ROOT/'experiments/risk_field_decision'
sys.path.insert(0,str(EXPERIMENT))
from field_campaign import save

def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()

progress=json.loads((HERE/'progress.json').read_text())
assert progress['status'] in ('REGRESSIONS_COMPLETE','COMPLETE') and not progress['remaining']
subprocess.check_call([sys.executable,str(HERE/'make_report.py')])
variant=EXPERIMENT/'variants/stable_continuation'
frozen=HERE/'policies/r20a'
identity=json.loads((frozen/'identity.json').read_text())
checks=dict(installed_variant_exact=all(sha(variant/name)==value for name,value in identity.items()),
 default_r19_unchanged=all(sha(EXPERIMENT/name)==value for name,value in json.loads((HERE/'policies/r19/identity.json').read_text()).items()),
 parent_unchanged=sha(ROOT/'simulation/leaderboard/team_code/trustrisk/multilevel_decision.py')=='d3c4e777a20a897cd6031db34cb331784267a506bb4f726a70d145708603f2ac',
 checks_77='Ran 77 tests' in (HERE/'unit_checks_release.log').read_text() and '\nOK\n' in (HERE/'unit_checks_release.log').read_text(),
 r19_report_unchanged=sha(ROOT/'results/field_planning_20261113_r19/report_r19_all.json')=='7187be5cd4e01a41d239a78a60f6039c1c376f5a48ef7862686d7c2a6b4baf4a')
control_equality=[]
for case,condition in [('RTV_Q08','C0'),('R3A_F01','C0'),('R2A_F01','C1'),('CUT_Q01','C1')]:
    trial=HERE/'trials/r20a'/case/condition
    old=Path(json.loads((trial/'comparison.json').read_text())['baseline_folder'])
    def controls(folder):
        return {r['step']:r['returned_controls'] for r in map(json.loads,next(folder.glob('*_applied_control.jsonl')).read_text().splitlines())}
    baseline,candidate=controls(old),controls(trial/'run')
    control_equality.append(dict(case=case,condition=condition,controls=len(candidate),exact=baseline==candidate))
checks['protected_regression_controls_exact']=all(row['exact'] for row in control_equality)
bev=[]
for case,condition in [('GHO_Q09','C1'),('RTV_Q08','C0')]:
    result=json.loads((HERE/'trials/r20a'/case/condition/'run/bev_capture/alignment_audit.json').read_text())
    bev.append(result)
checks['same_frame_gui']=all(all(result['checks'].values()) and result['telemetry_present'] for result in bev)
documents=[EXPERIMENT/'风险场规划使用说明.md',EXPERIMENT/'README.md',ROOT/'使用指南.md',variant/'README.md',HERE/'report.md']
missing=[];links=0
for document in documents:
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',document.read_text()):
        if target.startswith(('http:','https:','mailto:','#')):continue
        path=target.split('#')[0].strip('<>')
        if not path:continue
        links+=1
        if not (document.parent/path).exists():missing.append(dict(document=str(document),target=target))
checks['document_links']=not missing
client=carla.Client('127.0.0.1',41000);client.set_timeout(15)
checks['original_carla']=client.get_client_version()==client.get_server_version()=='784d9b9f'
remaining=[a.type_id for a in client.get_world().get_actors() if a.type_id.startswith(('vehicle.','walker.','sensor.'))]
checks['clean_world']=not remaining
receipt=dict(checks=checks,control_equality=control_equality,gui_frames=sum(r['frames'] for r in bev),
 checked_local_links=links,missing_links=missing,remaining_dynamic_actors=remaining,
 unit_log_sha256=sha(HERE/'unit_checks_release.log'),installed_policy_identity=identity,
 default_policy='accepted_r19',optional_policy=str(variant),report_sha256=sha(HERE/'report.json'))
save(HERE/'release_checks.json',receipt)
print(json.dumps(receipt,indent=2))
assert all(checks.values()),'Preserve failed final check for diagnosis'
# Keep the predeclared plan byte-identical to the hash stored in report.json.
# Completion belongs to the separate mutable progress record.
progress.update(status='COMPLETE',required_work_remaining=[])
save(HERE/'progress.json',progress)
