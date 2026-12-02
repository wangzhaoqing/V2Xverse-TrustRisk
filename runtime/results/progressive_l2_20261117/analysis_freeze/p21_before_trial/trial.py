"""One immutable native progressive-policy trial on the original project server."""
import argparse,json,os,signal,subprocess,sys,traceback
from pathlib import Path
import carla
ROOT=Path('/home/wangzhaoqing/V2Xverse/runtime');HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/risk_field_decision'))
from field_campaign import measure,save,digest
from bev.audit_capture import audit
p=argparse.ArgumentParser();p.add_argument('revision');p.add_argument('case');p.add_argument('condition');p.add_argument('--show-bev',action='store_true');a=p.parse_args()
trial=HERE/'trials'/a.revision/a.case/a.condition;trial.mkdir(parents=True,exist_ok=False);cell=trial/'run'
try:
 policy=HERE/'policies'/a.revision;identity=json.loads((policy/'identity.json').read_text())
 assert all(digest(policy/f)==h for f,h in identity.items())
 client=carla.Client('127.0.0.1',41000);client.set_timeout(80)
 assert client.get_client_version()==client.get_server_version()=='784d9b9f'
 assert not any(x.type_id.startswith(('vehicle.','walker.','sensor.')) for x in client.get_world().get_actors())
 world=client.load_world('Town05')
 command=['bash',str(ROOT/'scripts/with_legacy_paths.sh'),sys.executable,'-u',str(ROOT/'experiments/risk_field_decision/run_cell.py'),'--l2-field','--no-field-window','--policy-dir',str(policy),'--case',a.case,'--condition',a.condition,'--port','41000','--out',str(cell)]
 measure_in_runner=int(a.revision[1:])>=21
 if measure_in_runner:command.append('--measure-field')
 if a.show_bev:command.append('--show-bev')
 if a.case.startswith('R3A_'):command.append('--adaptive-bypass')
 env=dict(os.environ,PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''),FAST_EVAL='1',CUDA_LAUNCH_BLOCKING='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',DISPLAY=':1',SDL_VIDEO_WINDOW_POS='1700,300')
 if a.show_bev:env['V2X_BEV_CAPTURE_DIR']=str(cell/'bev_capture')
 save(trial/'command.json',{'argv':command,'policy_identity':identity})
 print('START',a.revision,a.case,a.condition,flush=True)
 with (trial/'native.log').open('x') as log:
  proc=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=log,stderr=log,start_new_session=True)
  try:code=proc.wait(timeout=2700)
  except subprocess.TimeoutExpired:
   os.killpg(proc.pid,signal.SIGTERM);raise
 if measure_in_runner and (cell/'measurement.json').is_file():
  result=json.loads((cell/'measurement.json').read_text())
  assert (result['case'],result['condition'])==(a.case,a.condition)
  assert result['field_audit_sha256']==digest(cell/'field_audit.json')
 else:
  result=measure(cell,world.get_map())
 result.update(revision=a.revision,folder=str(cell),returncode=code)
 save(cell/'measurement.json',result)
 old=ROOT/'results/field_planning_20261113_r19'/a.case/a.condition/'r19'
 baseline=json.loads((old/'measurement.json').read_text())
 checks=dict(execution_exit=code==0 or code==3 and result['task_complete'],evidence=result['evidence_ok'],safe=result['safe'],task=result['task_complete'],matched=all(result[k]==baseline[k] for k in ('case','condition','site_sha256','route_sha256','model_hashes')))
 bev=None
 if a.show_bev:
  bev=audit(cell,cell/'bev_capture',require_turn=a.case=='RTV_Q08',require_telemetry=True)
  save(cell/'bev_capture/alignment_audit.json',bev);checks['bev']=all(bev['checks'].values())
 keys=('native_status','route_pct','game_s','wall_s','stationary_after_staging_s','longest_stop_s','field_selected','task_complete','safe')
 receipt=dict(checks=checks,baseline_folder=str(old),baseline={k:baseline.get(k) for k in keys},candidate={k:result.get(k) for k in keys},progressive=result.get('progressive'),bev=bev,physical_offroad=result['physical_offroad'],collisions=result['collisions'])
 save(trial/'comparison.json',receipt);print(json.dumps(receipt,indent=2),flush=True)
 raise SystemExit(0 if all(checks.values()) else 4)
except Exception:
 save(trial/'failure.json',{'traceback':traceback.format_exc()});raise
