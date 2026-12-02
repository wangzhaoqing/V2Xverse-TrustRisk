import argparse,importlib.util,os,subprocess,sys,traceback,shutil
from pathlib import Path
from artifact_io import read,write,sha,verify
from delay_core import jobs_and_references,build_runtime,bind_runtime,coverage,validate_resume
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--package',required=True);p.add_argument('--main-run',required=True)
    p.add_argument('--origin-run',required=True);p.add_argument('--rec-run',required=True);p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=41000)
    p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    from verify_package import main as self_check
    self_check()
    if not(a.execute and a.exclusive_world):
        print('Plan only: same50 frozen instances x M1/M2 x 200/600ms =200 new jobs; reuse200 original0/400ms references. No scene/controller/model retuning or old-main/recovery90 rerun.');return
    root=Path(a.root).resolve();package=Path(a.package).resolve();mainrun=Path(a.main_run).resolve();origin=Path(a.origin_run).resolve();recrun=Path(a.rec_run).resolve();out=Path(a.out).resolve();binding=read(HERE/'PARENT_BINDING.json')
    print('Verifying frozen main, REC evidence and source identities; no CARLA/model run yet.',flush=True)
    verify(mainrun,binding['main_pins']);verify(mainrun,read(mainrun/'EVIDENCE.sha256.json'));verify(origin,binding['origin_pins'])
    verify(recrun,binding['rec_ablation_pins']);verify(recrun,read(recrun/'EVIDENCE.sha256.json'))
    if sha(package/'MANIFEST.sha256.json')!=binding['original_package_manifest_sha256']:raise ValueError('Original qualified package differs')
    verify(package,read(package/'MANIFEST.sha256.json'));sys.path.insert(0,str(package))
    spec=importlib.util.spec_from_file_location('tr_original_qualification',package/'run_matrix_v2.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    frozen=origin/'freeze/MAIN_QUALIFICATION.json';q,matrix=original.validate(frozen,'main');mainstate=read(mainrun/'state.json')
    if mainstate['lock']['root']!=str(root) or mainstate['lock']['port']!=a.port or Path(mainstate['lock']['parent']).resolve()!=origin:raise ValueError('Frozen origin/root/port differs')
    jobs,references=jobs_and_references(matrix,mainstate)
    lock=dict(helper=sha(HERE/'MANIFEST.sha256.json'),package=sha(package/'MANIFEST.sha256.json'),qualification=sha(frozen),
        main_evidence=sha(mainrun/'EVIDENCE.sha256.json'),rec_evidence=sha(recrun/'EVIDENCE.sha256.json'),root=str(root),mainrun=str(mainrun),origin=str(origin),recrun=str(recrun),port=a.port)
    from suite_io import files,archive
    if a.resume:
        state=read(out/'state.json');validate_resume(out,state,jobs,lock,references)
    else:
        out.mkdir(parents=True,exist_ok=False);state=dict(lock=lock,records={},unresolved={},attempts=[])
        write(out/'DELAY_JOB_MATRIX.json',dict(jobs=jobs,expected=200,selection='Every frozen physical instance, both M1/M2, both new delays'))
        write(out/'MAIN_M1_M2_REFERENCES.json',references);write(out/'PROVENANCE.json',binding);write(out/'ROBUSTNESS_PROTOCOL.json',read(HERE/'ROBUSTNESS_PROTOCOL.json'))
    efficiency_source=HERE/'verified_efficiency'
    efficiency_pins={name[len('verified_efficiency/'):]:h for name,h in read(HERE/'MANIFEST.sha256.json').items() if name.startswith('verified_efficiency/')}
    if not efficiency_pins:raise ValueError('Verified existing-log efficiency evidence missing')
    if not a.resume:shutil.copytree(efficiency_source,out/'existing_efficiency')
    verify(out/'existing_efficiency',efficiency_pins)
    runtime=build_runtime(frozen.parent/'runtime',out/'delay_runtime');bind_runtime(runtime,state,a.resume);write(out/'state.json',state);error=None
    try:
        sys.path.insert(0,str(runtime));from run_check import snapshot
        from world_session import Session
        initial=snapshot(root)
        if initial!=read(package/'PARENT_BINDING.json')['source_model_identity']:raise ValueError('Source/model identity changed')
        with Session(a.port) as world:
            for job in jobs:
                key=job['job_id']
                if key in state['records']:continue
                if key in state['unresolved'] or any(v['key']==key for v in state['attempts']):raise ValueError('Prior failed/unsealed attempt retained; no retry')
                world.idle();stage=out/key;env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                cmd=[sys.executable,str(runtime/'run_delay_cell.py'),'--root',str(root),'--out',str(stage),'--site',str(frozen.parent/job['case_file']),
                    '--method',job['method'],'--condition',job['condition'],'--port',str(a.port),'--m1-id','T0']
                att=dict(key=key,sealed=False);state['attempts'].append(att);write(out/'state.json',state);print('Delay extension '+key,flush=True)
                with (out/(key+'.log')).open('x',encoding='utf8') as stream:proc=subprocess.run(cmd,cwd=str(root),env=env,stdout=stream,stderr=subprocess.STDOUT)
                stage.mkdir(exist_ok=True);att.update(sealed=True,returncode=proc.returncode,files=files(stage),log_sha256=sha(out/(key+'.log')));write(out/'state.json',state);world.idle()
                if proc.returncode:raise RuntimeError('Delay execution/evidence failure retained: '+key)
                endpoint=read(stage/'formal_endpoint.json');completion=read(stage/'prescribed_completion.json');receipt=read(stage/'delay_execution_receipt.json')
                if endpoint['errors'] or not endpoint['endpoint_complete'] or completion['errors'] or receipt['method']!=job['method'] or receipt['configured_delay_s']!=job['configured_delay_s']:raise ValueError('Delay endpoint/backend receipt incomplete')
                state['records'][key]=dict(job=job,endpoint=endpoint,completion=completion,delay_execution=receipt,extension_registered=True)
                write(out/'state.json',state);write(out/'summary.json',coverage(jobs,state))
        if snapshot(root)!=initial:raise ValueError('Source/model changed during delay extension')
        verify(package,read(package/'MANIFEST.sha256.json'));verify(frozen.parent,q['evidence_files'])
        verify(mainrun,binding['main_pins']);verify(recrun,binding['rec_ablation_pins'])
    except Exception as exc:
        if state['attempts']:
            latest=state['attempts'][-1];key=latest['key']
            if latest['sealed'] and key not in state['records'] and key not in state['unresolved']:
                stage=out/key;ep=read(stage/'formal_endpoint.json') if (stage/'formal_endpoint.json').exists() else None
                state['unresolved'][key]=dict(job=next(j for j in jobs if j['job_id']==key),review='EXECUTION_OR_ENDPOINT_UNRESOLVED',raw_endpoint=ep,
                    primary_collision=None,safe_result_assigned=False,requires_review=True,automatic_retry=False)
        error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        write(out/'state.json',state);write(out/'summary.json',coverage(jobs,state,error))
        from delay_analysis import analyse
        try:analyse(jobs,state,references,out/'analysis',out)
        except Exception as exc:
            (out/'analysis_failure.txt').write_text(traceback.format_exc(),encoding='utf8')
            if error is None:error='Analysis failure: '+repr(exc);write(out/'summary.json',coverage(jobs,state,error))
        print(str(archive(out)),flush=True)
    if error:raise SystemExit(2)
if __name__=='__main__':main()
