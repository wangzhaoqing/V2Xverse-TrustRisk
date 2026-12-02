"""Finish the stopped RTV post-run audit from its original P21 records."""
import hashlib
import json
import sys
from pathlib import Path
import carla

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/risk_field_decision'))
from compare import summarize
from field_campaign import measure, save
from trial_result import write_comparison


def sha(path):
    with path.open('rb') as stream:
        h=hashlib.sha256()
        for data in iter(lambda:stream.read(1024*1024),b''):
            h.update(data)
    return h.hexdigest()


def main():
    trial=HERE/'trials/p21/RTV_Q08/C0'
    run=trial/'run'
    assert not any((p).exists() for p in (trial/'comparison.json',run/'field_audit.json',run/'measurement.json'))
    fail=trial/'failure.json'
    assert 'subprocess.TimeoutExpired' in fail.read_text() and '2700' in fail.read_text()
    identity=json.loads((HERE/'policies/p21/identity.json').read_text())
    command=json.loads((trial/'command.json').read_text())
    assert identity==command['policy_identity'] and all(sha(HERE/'policies/p21'/f)==h for f,h in identity.items())
    native=json.loads((run/'evaluator_process.json').read_text())
    assert native['status']=='EXITED' and native['returncode']==0
    assert native['stdout_sha256']==sha(run/'evaluator.log')
    native_results=sorted(Path(native['result_root']).rglob('results.json'))
    records=[rec for p in native_results for rec in json.loads(p.read_text())['_checkpoint']['records']]
    assert len(records)==1 and (run/'M2_C0_scene_end.json').is_file()
    assert any(p.stat().st_size for p in (run/'carla_recording').glob('*.log'))
    freeze=json.loads((HERE/'analysis_freeze/p21_before_trial/identity.json').read_text())
    for name in ('compare.py','progressive_audit.py','field_campaign.py','observed_surface.py','bev/audit_capture.py','run_cell.py'):
        rel='experiments/risk_field_decision/'+name
        assert sha(ROOT/rel)==freeze[rel], rel
    client=carla.Client('127.0.0.1',41000);client.set_timeout(30.)
    assert client.get_server_version()==client.get_client_version()=='784d9b9f'
    road=client.get_world().get_map()
    assert hashlib.sha256(road.to_opendrive().encode()).hexdigest()==sha(run/'Town05_geometry.xodr')
    inputs=(list(run.glob('*.jsonl'))+list((run/'carla_recording').glob('*.log'))
            +list((run/'bev_capture').glob('*.json*'))+native_results
            +[run/p for p in ('development_identity.json','evaluator_process.json','M2_C0_scene_end.json',
                              'site.json','Town05_geometry.xodr','navigation_route.json')]+[trial/'command.json',fail])
    before={str(p):sha(p) for p in inputs}
    epoch=dict(original_driver='Timed out in postprocessing after native exit',original_timeout_sha256=sha(fail),
               native_returncode=native['returncode'],native_record=records[0]['status'],
               native_result_root=native['result_root'],policy_identity_sha256=sha(HERE/'policies/p21/identity.json'),
               inputs=before,simulator_ticks=0,recovery_source_sha256=sha(Path(__file__)),
               comparison_source_sha256=sha(HERE/'trial_result.py'),status='REBUILDING')
    save(trial/'audit_recovery.json',epoch)
    print('Rebuilding frozen auditor outputs from completed native records',flush=True)
    summary=summarize(run)
    result=measure(run,road,summary=summary)
    assert all(sha(Path(p))==v for p,v in before.items()), 'Recorded evidence changed during recovery'
    audit_path=run/'field_audit.json';save(audit_path,summary)
    result.update(field_audit_sha256=sha(audit_path),revision='p21',folder=str(run),
                  returncode=native['returncode'],returncode_source='recorded native evaluator',
                  original_driver_timed_out=True,audit_recovered=True)
    save(run/'measurement.json',result)
    receipt=write_comparison(trial,result,ROOT/'results/field_planning_20261113_r19/RTV_Q08/C0/r19',
                             native['returncode']==0,True)
    good=all(receipt['checks'].values())
    epoch.update(status='PASSED' if good else 'FAILED',input_hashes_reverified=True,
                 checks=receipt['checks'],comparison_sha256=sha(trial/'comparison.json'))
    save(trial/'audit_recovery.json',epoch)
    print(epoch['status'],receipt['checks'],flush=True)
    return 0 if good else 4


if __name__=='__main__':
    sys.exit(main())
