"""Bounded startup check on existing GHO. Eight cells; no scene/parameter search."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tarfile,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def evidence(p):return {f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts and f.name!='EVIDENCE.sha256.json'}
def verify(p,hashes):
 p=p.resolve()
 for name,digest in hashes.items():
  f=(p/name).resolve()
  if p not in f.parents or not f.is_file() or sha(f)!=digest:raise ValueError('Evidence mismatch: '+name)
def snapshot(root):
 expected=read(HERE/'SOURCE_MODEL_REFERENCE.json');result=dict(source={},models=[])
 for rel,h in expected['source'].items():
  p=root/rel
  if not p.is_file() or sha(p)!=h:raise ValueError('Project source identity mismatch: '+rel)
  result['source'][rel]=h
 for original,h in expected['models']:
  rel=original.split('/V2Xverse/',1)[1];p=root/rel
  if not p.is_file() or sha(p)!=h:raise ValueError('Model identity mismatch: '+rel)
  result['models'].append(dict(path=rel,sha256=h))
 return result

def summarize(state,error):
 results=[]
 for job in read(HERE/'CHECK_PLAN.json')['jobs']:
  r=state['records'].get(job['key'])
  if r:results.append(dict(method=job['method'],condition=job['condition'],stage=r['stage'],
   outcome=r['result']['outcome'],startup=r['result']['startup_audit'],event_evidence=r['result']['event_evidence']))
 complete=error is None and len(results)==8 and all(not r['startup']['errors'] for r in results)
 return dict(status='COMMON_STARTUP_CHECK_COMPLETE' if complete else 'COMMON_STARTUP_CHECK_INCOMPLETE',
  expected_cells=8,completed_cells=len(results),launches=len(state['attempts']),maximum_launches=12,
  execution_completed=complete,error=error,results=results,
  case='GHO_B',case_parameters_changed=False,new_scenes_constructed=0,proposed_formal_instances_used=0,
  full_138_cell_development_regression_repeated=False,
  scope='Eight new adapter-integration checks on old development GHO_B; proposed formal 50 cases untouched',
  M1_retuned=False,M2_changed=False,formal_main_runs=0,formal_recovery_runs=0,
  remaining=['50-case independent risk strata and declared target corridor/priority review','Formal terminal/official metric contract','Original holdout-layout requirement','30 concrete recovery instances'])

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True)
 p.add_argument('--receipt',required=True);p.add_argument('--port',type=int,default=41000)
 p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 from verify_package import main as check
 check();plan=read(HERE/'CHECK_PLAN.json')
 if not(a.execute and a.exclusive_world):
  print('Plan only: existing development GHO_B, four fixed methods x C0/C1=8 startup cells; no CARLA connection.');return
 root=Path(a.root).resolve();out=Path(a.out).resolve();prior=Path(a.receipt).resolve()
 verify(prior,read(HERE/'PRIOR_RECEIPT_PINS.json'))
 lock=dict(package=sha(HERE/'MANIFEST.sha256.json'),root=str(root),port=a.port,receipt=str(prior))
 if a.resume:
  state=read(out/'state.json')
  if state['lock']!=lock:raise ValueError('Resume identity mismatch')
  for attempt in state['attempts']:
   if not attempt.get('sealed'):raise ValueError('Unsealed interrupted cell; preserve and review before resume')
   verify(out/attempt['stage'],attempt['files'])
   if sha(out/(attempt['stage']+'_launcher.log'))!=attempt['launcher_sha256']:raise ValueError('Launcher evidence changed')
  for r in state['records'].values():
   if read(out/r['stage']/'smoke_summary.json')['results'][0]!=r['result']:raise ValueError('Cached result differs from evidence')
 else:
  out.mkdir(parents=True,exist_ok=False);state=dict(lock=lock,records={},attempts=[])
 write(out/'state.json',state);error=None
 try:
  initial=snapshot(root)
  if 'source_model_identity' in state and state['source_model_identity']!=initial:raise ValueError('Source/model changed across resume')
  state['source_model_identity']=initial;write(out/'state.json',state)
  cp=out/'retained_receipt';cp.mkdir(exist_ok=True)
  for name in ['freeze_receipt.json','SOURCE_MODEL_RECEIPT.json','METHOD_LOCK.json']:
   shutil.copyfile(prior/name,cp/name)
  import carla
  c=carla.Client('127.0.0.1',a.port);c.set_timeout(60.)
  def idle():
   w=c.get_world()
   if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in w.get_actors()):raise RuntimeError('World occupied; no deletion or reload')
   identity=dict(server=c.get_server_version(),client=c.get_client_version(),map_sha256=hashlib.sha256(w.get_map().to_opendrive().encode()).hexdigest())
   if identity['server']!='784d9b9f' or identity['client']!=identity['server'] or identity['map_sha256']!=plan['map_sha256']:raise RuntimeError('CARLA/Town05 identity mismatch; no map reload')
   if state.get('carla_identity',identity)!=identity:raise ValueError('CARLA identity changed')
   state['carla_identity']=identity
  for job in plan['jobs']:
   key=job['key']
   if key in state['records']:continue
   if len(state['attempts'])>=12:raise RuntimeError('12-launch budget exhausted; no automatic extension')
   idle();stage=key+'_a'+str(1+sum(r['key']==key for r in state['attempts']));folder=out/stage
   attempt=dict(key=key,stage=stage,sealed=False);state['attempts'].append(attempt);write(out/'state.json',state)
   env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None)
   args=[sys.executable,str(HERE/'run_method_cell.py'),'--root',str(root),'--out',str(folder),
    '--site',str(HERE/'cases'/(plan['case']+'.json')),'--method',job['method'],'--condition',job['condition'],'--port',str(a.port),'--m1-id','T0']
   print('Running '+key,flush=True)
   with (out/(stage+'_launcher.log')).open('x') as log:proc=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT)
   attempt.update(sealed=True,returncode=proc.returncode,files=evidence(folder),launcher_sha256=sha(out/(stage+'_launcher.log')));write(out/'state.json',state)
   if proc.returncode or not (folder/'smoke_summary.json').is_file():raise RuntimeError('Cell execution/audit failed; inspect '+stage)
   summary=read(folder/'smoke_summary.json')
   if summary['error'] is not None or len(summary['results'])!=1:raise ValueError('Incomplete cell report: '+stage)
   r=summary['results'][0]
   if not r['evidence_complete'] or r['startup_audit']['errors']:raise ValueError('Startup evidence incomplete: '+stage)
   idle();state['records'][key]=dict(stage=stage,result=r);write(out/'state.json',state);write(out/'summary.json',summarize(state,None))
  final=snapshot(root)
  if final!=initial:raise ValueError('Project source/model changed during batch')
  write(out/'FINAL_SOURCE_MODEL_RECEIPT.json',final)
 except Exception as exc:error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
 finally:
  report=summarize(state,error);write(out/'summary.json',report);write(out/'state.json',state)
  excluded=[p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() and any(s.endswith('_native_points') for s in p.parts)]
  write(out/'BUNDLE_SCOPE.json',dict(excluded_raw_point_files=excluded,raw_retained_on_server=True))
  write(out/'EVIDENCE.sha256.json',evidence(out))
  archive=Path(str(out)+'_review_'+time.strftime('%Y%m%d_%H%M%S')+'.tar.gz')
  with tarfile.open(str(archive),'x:gz') as t:
   for f in sorted(out.rglob('*')):
    if f.is_file() and '__pycache__' not in f.parts and not any(s.endswith('_native_points') for s in f.parts):t.add(str(f),arcname=out.name+'/'+f.relative_to(out).as_posix())
  print(json.dumps({k:report[k] for k in ['status','completed_cells','launches','error']},indent=2));print(str(archive),flush=True)
 if error:raise SystemExit(2)

if __name__=='__main__':main()
