"""Formal-only runner for a sealed integrated freeze; failures remain outcomes."""
import argparse,collections,os,subprocess,sys,traceback
from pathlib import Path
from suite_io import read,write,sha,files,verify,archive
from world_session import Session
HERE=Path(__file__).resolve().parent

def validate(qpath,scope):
    qpath=Path(qpath).resolve();q=read(qpath);folder=qpath.parent
    if q.get('version')!='V2_QUALIFICATION_V2' or q.get('scope')!=scope or q.get('ready') is not True:raise ValueError('This scope is not qualified')
    if q.get('package_manifest_sha256')!=sha(HERE/'MANIFEST.sha256.json'):raise ValueError('Qualification/package mismatch')
    verify(folder,q['evidence_files']);runtime=folder/'runtime'
    if sha(runtime/'MANIFEST.sha256.json')!=q['runtime_manifest_sha256']:raise ValueError('Frozen runtime manifest changed')
    verify(runtime,read(runtime/'MANIFEST.sha256.json'))
    protocol=read(folder/'FROZEN_PROTOCOL.json')
    for name,h in protocol['method_lock']['modules'].items():
        if sha(runtime/name)!=h:raise ValueError('Method/scenario module differs from frozen version: '+name)
    if not read(folder/q['closeout_receipt'])['native_terminal_gate']:raise ValueError('Native terminal gate missing')
    matrix=read(folder/q['matrix_file'])['jobs'];entries=read(folder/q['instance_qualification'])['records']
    cases={r['candidate_id']:r for r in entries}
    if len(matrix)!=(400 if scope=='main' else 90) or len({j['job_id'] for j in matrix})!=len(matrix):raise ValueError('Invalid paired matrix size')
    if len(cases)!=(50 if scope=='main' else 30):raise ValueError('Invalid instance set')
    expected={(m,c) for m in (['M0','M1','M2','O_CV'] if scope=='main' else ['M0','M1','M2']) for c in (['C0','C1'] if scope=='main' else ['C0'])}
    for cid,r in cases.items():
        if {(j['method'],j['condition']) for j in matrix if j['candidate_id']==cid}!=expected:raise ValueError('Incomplete pairing: '+cid)
        if not r['physical_accepted'] or not r['corridor_accepted'] or not r['evidence'] or any(n not in q['evidence_files'] for n in r['evidence']):raise ValueError('Instance gate incomplete: '+cid)
        if sha(folder/r['case_file'])!=r['case_sha256']:raise ValueError('Case changed: '+cid)
        from case_contract import validate as validate_case
        case=read(folder/r['case_file']);validate_case(case)
        if case['candidate_id']!=cid:raise ValueError('Case ID/instance mismatch')
        route=read(runtime/'PUBLISHED_ROUTES'/(cid+'.json'))
        if not route.get('accepted') or route.get('case_sha256')!=r['case_sha256'] or route.get('map_sha256')!=case['opendrive_sha256']:raise ValueError('Published route binding mismatch')
    if scope=='main':
        for f in ['GHO','ULT','IVI','CUT','RTV']:
            if collections.Counter(r['risk_label'] for r in entries if r['family']==f)!=dict(LOW=3,BOUNDARY=4,HIGH=3):raise ValueError('Risk allocation not supported: '+f)
        held=[r for r in entries if r['held_out_layout']]
        if len(held)!=1 or held[0]['candidate_id']!='GHO_HOLDOUT_01' or held[0]['holdout_history_evidence'] not in q['evidence_files']:raise ValueError('Held-out slot incomplete')
    else:
        if collections.Counter(r['state'] for r in entries)!=dict(R1A=5,R1B=5,R2A=5,R2B=5,R3A=5,R3B=5):raise ValueError('Recovery states incomplete')
        if not {'PEDESTRIAN','CYCLIST'}<={r['target_semantic'] for r in entries}:raise ValueError('Recovery VRU coverage missing')
    for j in matrix:
        r=cases[j['candidate_id']]
        if j['case_sha256']!=r['case_sha256'] or j['case_file']!=r['case_file']:raise ValueError('Matrix case binding changed')
        if scope=='main' and (j.get('risk_label')!=r['risk_label'] or j.get('held_out_layout')!=r['held_out_layout']):raise ValueError('Matrix risk/layout annotation mismatch')
    return q,matrix

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--scope',choices=['main','recovery'],required=True)
    p.add_argument('--reuse-formal');p.add_argument('--qualification',required=True);p.add_argument('--port',type=int,default=41000);p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    from verify_package import main as package_check
    package_check()
    if not(a.execute and a.exclusive_world):print('Plan-only formal '+a.scope+'; no CARLA connection');return
    qpath=Path(a.qualification).resolve();q,matrix=validate(qpath,a.scope);freeze=qpath.parent;runtime=freeze/'runtime';root=Path(a.root).resolve();out=Path(a.out).resolve()
    lock=dict(reuse_formal=a.reuse_formal,package=sha(HERE/'MANIFEST.sha256.json'),qualification=sha(qpath),root=str(root),scope=a.scope,port=a.port)
    if a.resume:
        state=read(out/'state.json')
        if state['lock']!=lock:raise ValueError('Formal resume identity mismatch')
        for att in state['attempts']:
            if not att['sealed']:raise ValueError('Unsealed attempt retained; infrastructure review required')
            verify(out/att['key'],att['files'])
            if sha(out/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Launcher log changed')
    else:
        out.mkdir(parents=True,exist_ok=False);state=dict(lock=lock,records={},attempts=[])
        if a.reuse_formal:
            if a.scope!='recovery':raise ValueError('Only preceding39 recovery cells may be imported')
            from import_release import formal_records
            state['records']=formal_records(Path(a.reuse_formal).resolve(),out,matrix,runtime)
    write(out/'state.json',state);error=None
    try:
        sys.path.insert(0,str(runtime));from run_check import snapshot
        initial=snapshot(root)
        if initial!=read(HERE/'PARENT_BINDING.json')['source_model_identity']:raise ValueError('Source/model identity mismatch')
        with Session(a.port) as world:
            for j in matrix:
                key=j['job_id']
                if key in state['records']:continue
                if any(x['key']==key for x in state['attempts']):raise RuntimeError('Failed attempt retained; no automatic retry')
                world.idle();stage=out/key;env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                command=[sys.executable,str(runtime/('run_method_cell.py' if a.scope=='main' else 'run_recovery_cell.py')),'--root',str(root),'--out',str(stage),'--site',str(freeze/j['case_file']),'--method',j['method'],'--condition',j['condition'],'--port',str(a.port),'--m1-id','T0']
                state['attempts'].append(dict(key=key,sealed=False));write(out/'state.json',state);print('Formal '+key,flush=True)
                with (out/(key+'.log')).open('x') as log:proc=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                if not stage.exists():stage.mkdir()
                state['attempts'][-1].update(sealed=True,returncode=proc.returncode,files=files(stage),log_sha256=sha(out/(key+'.log')));write(out/'state.json',state)
                world.idle()
                if proc.returncode:raise RuntimeError('Infrastructure/evidence failure: '+key)
                endpoint=read(stage/'formal_endpoint.json')
                if endpoint['errors']:raise RuntimeError('Endpoint evidence incomplete: '+key)
                result=dict(job=j,endpoint=endpoint,formal_registered=True,
                    completion=read(stage/('prescribed_completion.json' if a.scope=='main' else 'recovery_prescribed_completion.json')))
                if a.scope=='recovery':result['recovery']=read(stage/'recovery_evaluation.json')
                state['records'][key]=result;write(out/'state.json',state)
        if snapshot(root)!=initial:raise RuntimeError('Source/model changed')
    except Exception as exc:error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        write(out/'summary.json',dict(scope=a.scope,planned=len(matrix),completed=len(state['records']),error=error,results=list(state['records'].values()),automatic_retries=0,all_method_failures_retained=True,imported_completed=39 if a.reuse_formal else 0,new_completed=len(state['records'])-(39 if a.reuse_formal else 0)))
        print(str(archive(out)),flush=True)
    if error:raise SystemExit(2)
if __name__=='__main__':main()
