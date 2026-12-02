"""Run the published default entry against the accepted frozen policy identity."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/wangzhaoqing/V2Xverse/runtime')
EXPERIMENT = ROOT/'experiments/risk_field_decision'
RESULT = ROOT/'results/field_planning_20261113_r19'
RELEASE = RESULT/'release'
sys.path.insert(0, str(EXPERIMENT))

import carla
from field_campaign import measure, save
from field_analysis import diagnose
from field_report import frozen_policy
from bev.audit_capture import audit, rows

main_report = RESULT/'report_r19_all.json'
assert all(json.loads(main_report.read_text())['checks'].values())
cell = RELEASE/'default_smoke'
assert not cell.exists(), 'Preserve previous evidence; do not overwrite an attempted smoke run'
client = carla.Client('127.0.0.1', 41000)
client.set_timeout(80)
assert client.get_client_version() == client.get_server_version() == '784d9b9f'
assert not any(a.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))
               for a in client.get_world().get_actors())
world = client.load_world('Town05')
command = ['bash', str(ROOT/'scripts/with_legacy_paths.sh'), sys.executable,
           str(EXPERIMENT/'run_cell.py'), '--l2-field', '--show-bev', '--no-field-window',
           '--case', 'GHO_Q09', '--condition', 'C0', '--port', '41000', '--out', str(cell)]
environment = dict(os.environ, FAST_EVAL='1', CUDA_LAUNCH_BLOCKING='0', OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                   V2X_BEV_CAPTURE_DIR=str(cell/'bev_capture'))
save(RELEASE/'default_command.json', dict(argv=command,
     environment={k:environment[k] for k in ('FAST_EVAL', 'CUDA_LAUNCH_BLOCKING', 'OMP_NUM_THREADS',
                   'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'V2X_BEV_CAPTURE_DIR')}))
with (RELEASE/'default_native.log').open('x') as stream:
    code = subprocess.call(command, cwd=str(ROOT), env=environment, stdout=stream, stderr=stream)
measurement = measure(cell, world.get_map())
measurement.update(revision='r19', split='release_smoke', returncode=code, folder=str(cell))
save(cell/'measurement.json', measurement)
diagnostic = diagnose(cell)
save(cell/'diagnostics.json', diagnostic)
bev = audit(cell, cell/'bev_capture')
save(cell/'bev_capture/alignment_audit.json', bev)
identity = json.loads((cell/'development_identity.json').read_text())
drivers = sorted({r.get('display_driver') for r in rows(cell/'bev_capture/bev_frames.jsonl')})
checks = dict(full_matrix_accepted=True, evaluator_exit=code == 0,
              default_cli='--field-planner' not in command and '--policy-dir' not in command,
              default_selected_new_planner=identity['field_planner'] is True,
              same_frozen_policy=frozen_policy(RESULT, [measurement]),
              evidence=measurement['evidence_ok'], safe=measurement['safe'],
              full_route=measurement['task_complete'] and measurement['route_pct'] >= 99.99,
              actual_field_controls=measurement['field_selected'] > 0,
              protocol=diagnostic['protected_native_protocol'],
              diagnostics=all(v for v in diagnostic.values() if isinstance(v, bool)),
              bev_alignment=all(bev['checks'].values()),
              actual_selected_capture=bev['selected_field_captures'] > 0,
              actual_desktop_driver=drivers == ['x11'])
receipt = dict(checks=checks, main_report=str(main_report),
               main_report_sha256=hashlib.sha256(main_report.read_bytes()).hexdigest(),
               native_build=client.get_server_version(), port=41000, policy_revision='r19',
               runner_sha256=identity['runner_sha256'], display_drivers=drivers,
               smoke=dict(case='GHO_Q09', condition='C0', game_s=measurement['game_s'],
                          field_selected=measurement['field_selected'],
                          native_status=measurement['native_status']),
               bev=bev, unit_tests=73,
               unit_log_sha256=hashlib.sha256((RELEASE/'unit_checks.log').read_bytes()).hexdigest())
save(RELEASE/'validation.json', receipt)
print(json.dumps(receipt, indent=2))
raise SystemExit(0 if all(checks.values()) else 2)
