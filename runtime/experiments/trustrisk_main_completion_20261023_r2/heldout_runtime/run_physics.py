"""Five new layouts, <=40 launches. Never reruns the old 50 candidates."""
import argparse,hashlib,os,shutil,subprocess,sys,tarfile,traceback
from pathlib import Path
from calibration_rules import FAMILIES,MAP_SHA,read,write,timing_variant,aligned_case,pair_label
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def files(folder):return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='EVIDENCE.sha256.json'}
def verify(folder,identity):
 for name,digest in identity.items():
  p=(folder/name).resolve()
  if folder.resolve() not in p.parents or not p.is_file() or sha(p)!=digest:raise ValueError('Evidence changed: '+name)

def summary(state,error):
 result=[]
 for family in FAMILIES:
  cid=family+'_LAYOUT_01';labels=[]
  for repeat in range(3):
   c=state['records'].get(cid+'_coast_r'+str(repeat));r=state['records'].get(cid+'_reference_r'+str(repeat))
   if c and r:labels.append(dict(repeat=repeat,label=pair_label(c['report'],r['report'])))
  solos={mode:state['records'][cid+'_'+mode+'_r0']['report'] for mode in ['ego_solo','target_solo'] if cid+'_'+mode+'_r0' in state['records']}
  result.append(dict(family=family,candidate_id=cid,solo_passed=family in state['aligned_cases'],
   solo_outcomes={mode:dict(terminal=r['terminal'],passed=r['solo_path_screen'],ego_crossing_elapsed_s=r['ego_crossing_elapsed_s'],target_crossing_elapsed_s=r['target_crossing_elapsed_s']) for mode,r in solos.items()},pairs=labels,
   physical_repeat_qualified=len(labels)==3 and all(q['label']=='COAST_CONTACT_AND_CLEAN_PRIVILEGED_REFERENCE' for q in labels),
   legal_approval=False,information_constrained_feasibility='NOT_MEASURED',risk_level=None,formal_qualified=False))
 return dict(scope='One reserved GHO-layout engineering physics only; no method/model runs',error=error,
  launches=len(state['attempts']),maximum_launches=8,completed_probes=len(state['records']),families=result,
  completed_bounded_execution=error is None,physical_repeat_qualified_count=sum(r['physical_repeat_qualified'] for r in result),
  remaining_review_families=[r['family'] for r in result if not r['physical_repeat_qualified']],
  old_probes_rerun=0,model_runs=0,formal_main_runs=0,formal_recovery_runs=0,G0_G1='NOT_APPROVED',
  selection='First published layout per family; no backup/grid search after observing outcomes',
  next_status='PHYSICAL_REVIEW_REQUIRED' if error is None else 'EXECUTION_INCOMPLETE')

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=41000);p.add_argument('--out',required=True)
 p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 from verify_package import main as package_check
 package_check();plan=read(HERE/'PLAN.json')
 if not(a.execute and a.exclusive_world):
  print('Plan: 2 solo probes + 2 initial paired probes + up to 4 selective repeats; max8 launches. No CARLA connection.');return
 out=Path(a.out).resolve();lock=dict(package=sha(HERE/'MANIFEST.sha256.json'),port=a.port,map_sha256=MAP_SHA)
 if a.resume:
  state=read(out/'state.json')
  if state['lock']!=lock:raise ValueError('Resume identity mismatch')
  for attempt in state['attempts']:
   if not attempt.get('sealed'):raise ValueError('Interrupted unsealed probe; preserve for review before resume')
   verify(out/attempt['stage'],attempt['files'])
  for r in state['records'].values():
   if r['report']!=read(out/r['stage']/'report.json'):raise ValueError('Cached report mismatch')
 else:
  out.mkdir(parents=True,exist_ok=False);state=dict(lock=lock,attempts=[],records={},aligned_cases={})
 write(out/'state.json',state);error=None
 try:
  import carla
  client=carla.Client('127.0.0.1',a.port);client.set_timeout(60.)
  def idle():
   world=client.get_world()
   if any(x.type_id.startswith(('vehicle.','walker.','sensor.','controller.')) for x in world.get_actors()):raise RuntimeError('World occupied; no deletion or reload')
   identity=dict(server=client.get_server_version(),client=client.get_client_version(),map_sha256=hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest())
   if identity['server']!=identity['client'] or identity['map_sha256']!=MAP_SHA:raise RuntimeError('CARLA/map identity mismatch')
   if state.get('carla_identity',identity)!=identity:raise RuntimeError('CARLA identity changed')
   state['carla_identity']=identity
  def cell(family,mode,repeat,case):
   key=case['candidate_id']+'_'+mode+'_r'+str(repeat)
   if key in state['records']:return state['records'][key]['report']
   if len(state['attempts'])>=8:raise RuntimeError('Fixed 8-launch budget exhausted')
   idle();stage=key+'_a'+str(1+sum(q['key']==key for q in state['attempts']));folder=out/stage;folder.mkdir()
   for f in (HERE/'runtime').glob('*.py'):shutil.copyfile(f,folder/f.name)
   for name in ['map_support.py','opendrive_surface.py','crosswalk_geometry.py','Town05_geometry.xodr','probe_layout.py','calibration_rules.py','placement_guard.py','reference_surface.py','startup.py','spawn_validation.py']:
    shutil.copyfile(HERE/name,folder/name)
   write(folder/'site.json',timing_variant(case,mode));staged=files(folder)
   attempt=dict(key=key,stage=stage,sealed=False);state['attempts'].append(attempt);write(out/'state.json',state)
   env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None)
   print('Running '+key,flush=True)
   with (folder/'execution.log').open('x') as log:
    result=subprocess.run([sys.executable,str(folder/'probe_layout.py'),'--port',str(a.port),'--mode',mode],env=env,stdout=log,stderr=subprocess.STDOUT)
   verify(folder,staged);attempt.update(sealed=True,returncode=result.returncode,files=files(folder));write(out/'state.json',state)
   if result.returncode or not (folder/'report.json').is_file():raise RuntimeError('Probe infrastructure failure; inspect '+stage)
   report=read(folder/'report.json')
   if report['errors'] or report['restoration_errors'] or report['frame_gaps'] or report['unmatched_collision_frames'] or report['control_replay_errors']:raise RuntimeError('Control/clock/restoration/evidence failure; inspect '+stage)
   idle();state['records'][key]=dict(stage=stage,report=report);write(out/'state.json',state);write(out/'summary.json',summary(state,None))
   return report
  initial={}
  # Round-robin families; a physical outcome failure does not block other families.
  for mode in ['ego_solo','target_solo']:
   for family in FAMILIES:
    case=read(HERE/'cases'/(family+'_LAYOUT_01.json'));cell(family,mode,0,case)
  for family in FAMILIES:
   cid=family+'_LAYOUT_01';e=state['records'][cid+'_ego_solo_r0']['report'];t=state['records'][cid+'_target_solo_r0']['report']
   if not(e['solo_path_screen'] and t['solo_path_screen']):continue
   case=aligned_case(read(HERE/'cases'/(cid+'.json')),e,t)
   if family in state['aligned_cases'] and state['aligned_cases'][family]!=case:raise ValueError('Frozen alignment differs from measured solos')
   state['aligned_cases'][family]=case;write(out/(cid+'_aligned.json'),case);write(out/'state.json',state)
  for mode in ['coast','reference']:
   for family in FAMILIES:
    if family in state['aligned_cases']:cell(family,mode,0,state['aligned_cases'][family])
  for family in state['aligned_cases']:
   cid=family+'_LAYOUT_01';initial[family]=pair_label(state['records'][cid+'_coast_r0']['report'],state['records'][cid+'_reference_r0']['report'])
  state['repeat_selection']=[f for f in FAMILIES if initial.get(f)=='COAST_CONTACT_AND_CLEAN_PRIVILEGED_REFERENCE'];write(out/'state.json',state)
  for repeat in [1,2]:
   for mode in ['coast','reference']:
    for family in state['repeat_selection']:cell(family,mode,repeat,state['aligned_cases'][family])
 except Exception as exc:
  error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
 finally:
  report=summary(state,error);write(out/'summary.json',report);write(out/'state.json',state)
  write(out/'EVIDENCE.sha256.json',files(out));archive=Path(str(out)+('_resume' if a.resume else '')+'.tar.gz')
  if archive.exists():archive=Path(str(out)+'_export_'+__import__('time').strftime('%Y%m%d_%H%M%S')+'.tar.gz')
  with tarfile.open(str(archive),'x:gz') as tar:
   for f in sorted(out.rglob('*')):
    if f.is_file() and '__pycache__' not in f.parts:tar.add(str(f),arcname=out.name+'/'+f.relative_to(out).as_posix())
  print(__import__('json').dumps(dict(launches=report['launches'],completed_probes=report['completed_probes'],error=error),indent=2));print(str(archive),flush=True)
 if error:raise SystemExit(2)

if __name__=='__main__':main()
