"""Matched native trial against accepted r19; preserve every attempted run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import carla

ROOT=Path('/home/wangzhaoqing/V2Xverse/runtime')
HERE=Path(__file__).resolve().parent
EXPERIMENT=ROOT/'experiments/risk_field_decision'
sys.path.insert(0,str(EXPERIMENT))
from field_campaign import measure,save
from field_analysis import diagnose
from bev.audit_capture import audit


def main():
    p=argparse.ArgumentParser()
    p.add_argument('revision')
    p.add_argument('case')
    p.add_argument('condition',choices=['C0','C1'])
    p.add_argument('--show-bev',action='store_true')
    p.add_argument('--collect-only',action='store_true',help='Recover completed native evidence after a detached driver interruption')
    a=p.parse_args()
    policy=HERE/'policies'/a.revision
    identity=json.loads((policy/'identity.json').read_text())
    assert all(hashlib.sha256((policy/f).read_bytes()).hexdigest()==h for f,h in identity.items())
    trial=HERE/'trials'/a.revision/a.case/a.condition
    trial.mkdir(parents=True,exist_ok=a.collect_only)
    cell=trial/'run'
    client=carla.Client('127.0.0.1',41000);client.set_timeout(80)
    assert client.get_client_version()==client.get_server_version()=='784d9b9f'
    assert not any(x.type_id.startswith(('vehicle.','walker.','sensor.')) for x in client.get_world().get_actors())
    world=client.get_world() if a.collect_only else client.load_world('Town05')
    command=['bash',str(ROOT/'scripts/with_legacy_paths.sh'),sys.executable,'-u',
             str(EXPERIMENT/'run_cell.py'),'--l2-field','--no-field-window',
             '--policy-dir',str(policy),'--case',a.case,'--condition',a.condition,
             '--port','41000','--out',str(cell)]
    if a.show_bev:command.append('--show-bev')
    if a.case.startswith('R3A_'):command.append('--adaptive-bypass')
    env=dict(os.environ,FAST_EVAL='1',CUDA_LAUNCH_BLOCKING='0',OMP_NUM_THREADS='4',
             MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',DISPLAY=':1',
             SDL_VIDEO_WINDOW_POS='1700,300')
    if a.show_bev:env['V2X_BEV_CAPTURE_DIR']=str(cell/'bev_capture')
    if a.collect_only:
        assert (cell/'field_audit.json').is_file(),'Native wrapper did not finish writing its audit'
        saved=json.loads((cell/'evaluator_process.json').read_text())
        assert saved['status']=='EXITED','Never collect an unfinished native evaluation'
        code=saved['returncode']
    else:
        save(trial/'command.json',dict(argv=command,policy_identity=identity,
             bev_identity={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (EXPERIMENT/'bev').glob('*.py')}))
        print('START',a.revision,a.case,a.condition,flush=True)
        with (trial/'native.log').open('x') as stream:
            proc=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=stream,stderr=stream,start_new_session=True)
            try:code=proc.wait(timeout=2700)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
    m=measure(cell,world.get_map())
    m.update(revision=a.revision,split='targeted_wait_optimization',returncode=code,folder=str(cell),
             returncode_source='saved_native_evaluator' if a.collect_only else 'observed_run_cell_exit')
    save(cell/'measurement.json',m)
    d=diagnose(cell);save(cell/'diagnostics.json',d)
    old_dir=ROOT/'results/field_planning_20261113_r19'/a.case/a.condition/'r19'
    if (a.case,a.condition)==('GHO_Q09','C1'):
        old_dir=ROOT/'results/live_GHO_Q09_C1_20261116_1794840675640/run'
    old=json.loads((old_dir/'measurement.json').read_text())
    keys=('native_status','route_pct','game_s','stationary_after_staging_s','longest_stop_s','field_selected','safe','task_complete')
    prescribed_hold=bool(m.get('task') and m['task'].get('task')=='SAFE_HOLD' and m['task_complete'])
    checks=dict(evaluator_exit=code==0 or code==3 and prescribed_hold,evidence=m['evidence_ok'],safe=m['safe'],
        task_completed=m['task_complete'],native_protocol=all(v for v in d.values() if isinstance(v,bool)),
        matched_case=m['case']==old['case'] and m['condition']==old['condition'],
        matched_case_source=(cell/'site.json').read_bytes()==(old_dir/'site.json').read_bytes(),
        matched_route=(cell/'navigation_route.json').read_bytes()==(old_dir/'navigation_route.json').read_bytes())
    bev=None
    if a.show_bev:
        bev=audit(cell,cell/'bev_capture',require_turn=a.case=='RTV_Q08',require_telemetry=True)
        save(cell/'bev_capture/alignment_audit.json',bev)
        checks['bev_telemetry']=all(bev['checks'].values())
    if (a.case,a.condition)==('GHO_Q09','C1'):
        checks['less_stationary']=m['stationary_after_staging_s']<old['stationary_after_staging_s']-.05
        checks['route_time_nonincrease']=m['game_s']<=old['game_s']+.025
    receipt=dict(checks=checks,recovered_after_driver_interruption=a.collect_only,baseline_folder=str(old_dir),
        baseline_measurement_sha256=hashlib.sha256((old_dir/'measurement.json').read_bytes()).hexdigest(),
        baseline={k:old.get(k) for k in keys},candidate={k:m.get(k) for k in keys},
        collisions=m['collisions'],physical_offroad_frames=len(m['physical_offroad']),bev=bev)
    save(trial/'comparison.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)
    raise SystemExit(0 if all(checks.values()) else 4)


if __name__=='__main__':main()
