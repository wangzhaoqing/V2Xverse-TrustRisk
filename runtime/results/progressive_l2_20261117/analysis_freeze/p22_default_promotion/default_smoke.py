"""Validate the actual implicit --l2-field default after full acceptance."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

import carla

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/risk_field_decision'))
from field_campaign import digest, measure, save
from bev.audit_capture import audit
from prepare_release_docs import require_release_efficiency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    args = parser.parse_args()
    revision = args.revision
    report = json.loads((HERE/'report.json').read_text())
    assert report['revision'] == revision and report['status'] == 'TARGETED_REGRESSION_PASSED'
    report_sha = digest(HERE/'report.json')
    efficiency_comparison = require_release_efficiency(revision, HERE/'report.json')
    source = ROOT/'experiments/risk_field_decision/variants/progressive_l2'
    policy_file = HERE/'policies'/revision/'identity.json'
    policy = json.loads(policy_file.read_text())
    assert all(digest(source/name) == value for name, value in policy.items())
    release = HERE/'release'/revision
    release.mkdir(parents=True, exist_ok=False)
    cell = release/'default_smoke'
    try:
        client = carla.Client('127.0.0.1', 41000)
        client.set_timeout(80)
        assert client.get_client_version() == client.get_server_version() == '784d9b9f'
        assert not any(actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))
                       for actor in client.get_world().get_actors())
        world = client.load_world('Town05')
        command = ['bash', str(ROOT/'scripts/with_legacy_paths.sh'), sys.executable,
            '-u', str(ROOT/'experiments/risk_field_decision/run_cell.py'),
            '--l2-field', '--no-field-window', '--show-bev', '--case', 'GHO_Q09',
            '--condition', 'C1', '--port', '41000', '--out', str(cell)]
        assert '--policy-dir' not in command and '--field-planner' not in command
        env = dict(os.environ, PATH=str(Path(sys.executable).parent)+os.pathsep+
            os.environ.get('PATH', ''), FAST_EVAL='1', CUDA_LAUNCH_BLOCKING='0',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
            DISPLAY=':1', SDL_VIDEO_WINDOW_POS='1700,300',
            V2X_BEV_CAPTURE_DIR=str(cell/'bev_capture'))
        save(release/'command.json', dict(argv=command, frozen_policy=str(policy_file),
            frozen_policy_identity_sha256=digest(policy_file)))
        with (release/'native.log').open('x') as log:
            process = subprocess.Popen(command, cwd=str(ROOT), env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, close_fds=True)
            try:
                code = process.wait(timeout=2700)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                raise
        # run_cell finishes the independent audit before exiting. Reuse that
        # actual receipt so the smoke command pays its full audit cost once.
        audit_path = cell/'field_audit.json'
        result = measure(cell, world.get_map(), summary=json.loads(audit_path.read_text()))
        result['field_audit_sha256'] = digest(audit_path)
        save(cell/'measurement.json', result)
        bev = audit(cell, cell/'bev_capture', require_telemetry=True)
        save(cell/'bev_capture/alignment_audit.json', bev)
        staged = json.loads((cell/'development_identity.json').read_text())
        accepted = json.loads((HERE/'trials'/revision/'GHO_Q09/C1/run/measurement.json').read_text())
        copied = [name for name in policy if (cell/name).is_file()]
        reference = HERE/'trials'/revision/'GHO_Q09/C1/run'
        required = {'l2_field/risk_planner.py', 'l2_field/field.py',
            'l2_field/contact.py', 'l2_field/lattice.py', 'l2_field/execution_control.py',
            'l2_field/junction_road.py', 'l2_field/road_horizon.py', 'policy_manifest.json'}
        if 'l2_field/driving_surface.py' in policy:
            required.add('l2_field/driving_surface.py')
        if 'l2_field/execution_prefix.py' in policy:
            required.update(('l2_field/execution_prefix.py','l2_field/prefix_contact.py'))
        if 'l2_field/control_preview.py' in policy:
            required.add('l2_field/control_preview.py')
        if 'l2_field/route_corridor.py' in policy:
            required.add('l2_field/route_corridor.py')
            if result['checks'].get('route_corridor_rebuilt') is not True:
                raise ValueError('Default did not verify its fixed public route corridor')
        checks = dict(execution_exit=code == 0, evidence=result['evidence_ok'],
            safe=result['safe'], task=result['task_complete'],
            native_full_route=result['native_status'] == 'Completed' and result['route_pct'] >= 99.99,
            matched_case_route_models=all(result[key] == accepted[key] for key in
                ('case', 'condition', 'site_sha256', 'route_sha256', 'model_hashes')),
            implicit_default_command=True,
            accepted_report_unchanged=digest(HERE/'report.json') == report_sha,
            accepted_efficiency_comparison_unchanged=efficiency_comparison is None or
                digest(Path(efficiency_comparison['path'])) == efficiency_comparison['sha256'],
            runtime_policy_matches_frozen=set(copied)=={name for name in policy if (reference/name).is_file()} and
                required.issubset(copied) and
                all(digest(cell/name) == policy[name] for name in copied),
            resolved_policy_directory=staged.get('policy_directory') == str(source.resolve()),
            bev=all(bev['checks'].values()))
        keys = ('native_status', 'route_pct', 'game_s', 'wall_s',
            'stationary_after_staging_s', 'longest_stop_s', 'field_selected')
        validation = dict(status='PASSED' if all(checks.values()) else 'FAILED',
            validated_at=datetime.now(timezone.utc).isoformat(),
            revision=revision, native_build=client.get_server_version(), port=41000,
            main_report_sha256=report_sha, efficiency_comparison=efficiency_comparison,
            checks=checks, summary={key: result[key] for key in keys},
            frozen_source_files_matched=copied, source_identity_sha256=digest(policy_file),
            source_command=str(release/'command.json'), source_measurement=str(cell/'measurement.json'),
            bev=str(cell/'bev_capture/alignment_audit.json'),
            scope='Fresh implicit default-command smoke; not added to the seven-condition comparison.')
        save(release/'validation.json', validation)
        print(json.dumps(validation, indent=2))
        return 0 if all(checks.values()) else 4
    except Exception:
        save(release/'failure.json', dict(traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
