"""Continue original registered matrix without changing the frozen package."""
import argparse,importlib.util,os,subprocess,sys,traceback
from pathlib import Path
from carry_core import read,write,sha,verify,partition,summary,import_parent,target_terminal_review,verify_carry_values
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--package',required=True)
    p.add_argument('--parent-run',required=True);p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=41000)
    p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    from verify_package import main as self_check
    self_check()
    if not(a.execute and a.exclusive_world):print('Plan: retain frozen50 instances and400 jobs,50 valid results and1 unresolved target-contact terminal; run349 distinct unattempted jobs. No scenario qualification, method changes, retry or recovery run.');return
    root=Path(a.root).resolve();package=Path(a.package).resolve();parent=Path(a.parent_run).resolve();out=Path(a.out).resolve()
    binding=read(HERE/'PARENT_BINDING.json')
    verify(parent,binding['parent_pins']);verify(parent,read(parent/'EVIDENCE.sha256.json'))
    if sha(package/'MANIFEST.sha256.json')!=binding['original_package_manifest_sha256']:raise ValueError('Original qualified package differs')
    verify(package,read(package/'MANIFEST.sha256.json'))
    sys.path.insert(0,str(package))
    spec=importlib.util.spec_from_file_location('tr_original_frozen_runner',package/'run_matrix_v2.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    frozen=parent/'freeze/MAIN_QUALIFICATION.json';q,matrix=original.validate(frozen,'main');runtime=frozen.parent/'runtime'
    old=read(parent/'formal_main/state.json')
    if old['lock']['root']!=str(root) or old['lock']['port']!=a.port:raise ValueError('Original root/port differs; no implicit migration')
    lock=dict(helper=sha(HERE/'MANIFEST.sha256.json'),original_package=sha(package/'MANIFEST.sha256.json'),qualification=sha(frozen),
        parent_evidence=sha(parent/'EVIDENCE.sha256.json'),root=str(root),package=str(package),parent=str(parent),port=a.port)
    from suite_io import files,archive
    if a.resume:
        state=read(out/'state.json')
        if state['lock']!=lock:raise ValueError('Continuation resume identity mismatch')
        for att in state['attempts']:
            if not att['sealed']:raise ValueError('Interrupted unsealed continuation attempt retained; audit required')
            verify(out/att['key'],att['files'])
            if sha(out/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Continuation launcher log changed')
        verify_carry_values(parent,matrix,state,out)
    else:
        records,unresolved,pending=import_parent(parent,matrix)
        if len(records)!=binding['valid_completed'] or set(unresolved)!=set(binding['unresolved_jobs']):raise ValueError('Parent review set differs')
        out.mkdir(parents=True,exist_ok=False)
        state=dict(lock=lock,records=records,unresolved=unresolved,attempts=[],imported_valid_count=len(records),imported_unresolved_count=len(unresolved))
        write(out/'IMPORTED_RESULT_PROVENANCE.json',dict(parent=str(parent),pins=binding['parent_pins'],records=list(records),unresolved=list(unresolved),
            copied_raw_results=False,original_evidence_required=True,original_result_values_unchanged=True))
        write(out/'ORIGINAL_UNRESOLVED_REVIEW.json',unresolved)
    write(out/'state.json',state);error=None
    try:
        sys.path.insert(0,str(runtime))
        from run_check import snapshot
        from world_session import Session
        initial=snapshot(root)
        if initial!=read(package/'PARENT_BINDING.json')['source_model_identity']:raise ValueError('Source/model identity differs from frozen protocol')
        with Session(a.port) as world:
            for job in partition(matrix,state['records'],state['unresolved']):
                key=job['job_id']
                if any(att['key']==key for att in state['attempts']):raise ValueError('Prior failed attempt retained; no automatic retry')
                world.idle();stage=out/key
                env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                command=[sys.executable,str(runtime/'run_method_cell.py'),'--root',str(root),'--out',str(stage),'--site',str(frozen.parent/job['case_file']),
                    '--method',job['method'],'--condition',job['condition'],'--port',str(a.port),'--m1-id','T0']
                att=dict(key=key,sealed=False);state['attempts'].append(att);write(out/'state.json',state)
                print('Frozen main continuation '+key,flush=True)
                with (out/(key+'.log')).open('x') as log:proc=subprocess.run(command,cwd=str(root),env=env,stdout=log,stderr=subprocess.STDOUT)
                stage.mkdir(exist_ok=True);att.update(sealed=True,returncode=proc.returncode,files=files(stage),log_sha256=sha(out/(key+'.log')))
                write(out/'state.json',state);world.idle()
                if proc.returncode==0:
                    endpoint=read(stage/'formal_endpoint.json');completion=read(stage/'prescribed_completion.json')
                    if endpoint['errors'] or not endpoint['endpoint_complete']:raise ValueError('Endpoint evidence incomplete: '+key)
                    state['records'][key]=dict(job=job,endpoint=endpoint,formal_registered=True,completion=completion)
                else:
                    review=target_terminal_review(stage,job);state['unresolved'][key]=review
                    if not review['eligible_to_continue_other_jobs']:
                        write(out/'state.json',state);raise RuntimeError('Different unresolved execution/evidence failure retained; audit required: '+key)
                    print('Retained unresolved target-contact terminal; no retry or safe/collision-zero assignment: '+key,flush=True)
                write(out/'state.json',state);write(out/'summary.json',summary(matrix,state))
        if snapshot(root)!=initial:raise RuntimeError('Source/model changed during continuation')
        verify(package,read(package/'MANIFEST.sha256.json'));verify(frozen.parent,q['evidence_files'])
    except Exception as exc:
        error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        write(out/'state.json',state);write(out/'summary.json',summary(matrix,state,error));print(str(archive(out)),flush=True)
    if error:raise SystemExit(2)

if __name__=='__main__':main()
