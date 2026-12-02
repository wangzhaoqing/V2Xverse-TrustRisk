"""One immutable native progressive-policy trial on the original project server."""
import argparse,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import carla
ROOT=Path('/home/wangzhaoqing/V2Xverse/runtime');HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/risk_field_decision'))
from field_campaign import measure,save,digest
from trial_result import write_comparison


def wait_for_runner(process, receipt_path, native_timeout=2700, audit_timeout=3600, progress=None):
    if receipt_path is None:
        return process.wait(timeout=native_timeout)

    native_deadline = time.monotonic() + native_timeout
    while True:
        # The frozen evaluator rewrites STARTED in place after the native child exits.
        try:
            with receipt_path.open() as stream:
                receipt = json.load(stream)
                written_at = os.fstat(stream.fileno()).st_mtime
        except (FileNotFoundError, json.JSONDecodeError):
            receipt = {}
        if receipt.get('status') == 'EXITED' and type(receipt.get('returncode')) is int:
            age = max(0, time.time() - written_at)
            exited_at = time.monotonic() - age
            if exited_at <= native_deadline:
                try:
                    return process.wait(timeout=max(0, audit_timeout - age))
                except subprocess.TimeoutExpired as error:
                    raise TimeoutError('Offline field audit exceeded {}s after native EXITED'.format(
                        audit_timeout)) from error
        now = time.monotonic()
        remaining = native_deadline - now
        if remaining <= 0:
            raise TimeoutError('Native evaluator exceeded {}s before EXITED'.format(native_timeout))
        if progress is not None:
            remaining = min(remaining, progress.remaining(now))
        try:
            return process.wait(timeout=min(2, remaining))
        except subprocess.TimeoutExpired:
            pass


def stop_process_group(process):
    # A child may survive TERM even if the runner has already exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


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
  try:
   if a.revision == 'p22':
    from trial_native_progress import NativeProgress
    progress = NativeProgress(cell/('M2_'+a.condition+'_scene.jsonl'), cell/'evaluator.log')
    code = wait_for_runner(proc, cell/'evaluator_process.json', native_timeout=7200, progress=progress)
   else:
    code=wait_for_runner(proc,cell/'evaluator_process.json' if measure_in_runner else None)
  finally:
   if proc.returncode != 0:
    stop_process_group(proc)
 if measure_in_runner:
  result=json.loads((cell/'measurement.json').read_text())
  assert (result['case'],result['condition'])==(a.case,a.condition)
  assert result['field_audit_sha256']==digest(cell/'field_audit.json')
 else:
  result=measure(cell,world.get_map())
 result.update(revision=a.revision,folder=str(cell),returncode=code)
 save(cell/'measurement.json',result)
 old=ROOT/'results/field_planning_20261113_r19'/a.case/a.condition/'r19'
 execution_ok=code==0 or code==3 and result['task_complete']
 receipt=write_comparison(trial,result,old,execution_ok,a.show_bev)
 print(json.dumps(receipt,indent=2),flush=True)
 raise SystemExit(0 if all(receipt['checks'].values()) else 4)
except Exception:
 save(trial/'failure.json',{'traceback':traceback.format_exc()});raise
