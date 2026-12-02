"""Compare a fresh or recovered audited measurement with its recorded baseline."""
import json
from bev.audit_capture import audit
from field_campaign import save


def write_comparison(trial, result, baseline_folder, execution_ok, show_bev):
    cell = trial / 'run'
    baseline = json.loads((baseline_folder / 'measurement.json').read_text())
    checks = dict(execution_exit=execution_ok, evidence=result['evidence_ok'],
                  safe=result['safe'], task=result['task_complete'],
                  matched=all(result[k] == baseline[k] for k in
                              ('case', 'condition', 'site_sha256', 'route_sha256', 'model_hashes')))
    bev = None
    if show_bev:
        bev = audit(cell, cell/'bev_capture', require_turn=result['case']=='RTV_Q08',
                    require_telemetry=True)
        save(cell/'bev_capture/alignment_audit.json', bev)
        checks['bev'] = all(bev['checks'].values())
    keys = ('native_status', 'route_pct', 'game_s', 'wall_s', 'stationary_after_staging_s',
            'longest_stop_s', 'field_selected', 'task_complete', 'safe')
    receipt = dict(checks=checks, baseline_folder=str(baseline_folder),
                   baseline={k:baseline.get(k) for k in keys}, candidate={k:result.get(k) for k in keys},
                   progressive=result.get('progressive'), bev=bev,
                   physical_offroad=result['physical_offroad'], collisions=result['collisions'])
    save(trial/'comparison.json', receipt)
    return receipt
