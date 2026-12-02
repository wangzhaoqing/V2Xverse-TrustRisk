import argparse,importlib.util,os,subprocess,sys,traceback
from pathlib import Path
from artifact_io import read,write,sha,verify
from ablation_core import jobs_and_references,build_runtime,coverage,bind_runtime_manifest
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--package',required=True)
    p.add_argument('--main-run',required=True);p.add_argument('--origin-run',required=True);p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=41000)
    p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    from verify_package import main as self_check
    self_check()
    if not(a.execute and a.exclusive_world):print('Plan: preserve original400 matrix and399 valid+1 unresolved; reuse full M2 reference100; run100 REC_CAND_V5-removal jobs on the same50 instances x C0/C1. No case/threshold/model retuning or recovery90 rerun.');return
    root=Path(a.root).resolve();package=Path(a.package).resolve();mainrun=Path(a.main_run).resolve();origin=Path(a.origin_run).resolve();out=Path(a.out).resolve();binding=read(HERE/'PARENT_BINDING.json')
    print('Verifying sealed main evidence and original qualification; no CARLA/model run yet.',flush=True)
    verify(mainrun,binding['main_pins']);verify(mainrun,read(mainrun/'EVIDENCE.sha256.json'));verify(origin,binding['origin_pins'])
    if sha(package/'MANIFEST.sha256.json')!=binding['original_package_manifest_sha256']:raise ValueError('Original qualified package differs')
    verify(package,read(package/'MANIFEST.sha256.json'));sys.path.insert(0,str(package))
    spec=importlib.util.spec_from_file_location('tr_original_qualification',package/'run_matrix_v2.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    frozen=origin/'freeze/MAIN_QUALIFICATION.json';q,matrix=original.validate(frozen,'main');source_runtime=frozen.parent/'runtime'
    mainstate=read(mainrun/'state.json')
    if mainstate['lock']['root']!=str(root) or mainstate['lock']['port']!=a.port or Path(mainstate['lock']['parent']).resolve()!=origin:raise ValueError('Root/port/frozen origin identity mismatch')
    jobs,references=jobs_and_references(matrix,mainstate)
    lock=dict(helper=sha(HERE/'MANIFEST.sha256.json'),package=sha(package/'MANIFEST.sha256.json'),qualification=sha(frozen),
        main_evidence=sha(mainrun/'EVIDENCE.sha256.json'),root=str(root),mainrun=str(mainrun),origin=str(origin),port=a.port)
    from suite_io import files,archive
    if a.resume:
        state=read(out/'state.json')
        if state['lock']!=lock or read(out/'FULL_M2_REFERENCE_RESULTS.json')!=references:raise ValueError('Ablation resume identity/reference mismatch')
        for att in state['attempts']:
            if not att['sealed']:raise ValueError('Interrupted unsealed attempt; audit required')
            verify(out/att['key'],att['files'])
            if sha(out/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Ablation launcher log changed')
            if att['key'] not in state['records'] and att['key'] not in state['unresolved']:raise ValueError('Prior failure retained; no automatic retry')
        for key,value in state['records'].items():
            if value['endpoint']!=read(out/key/'formal_endpoint.json') or value['completion']!=read(out/key/'prescribed_completion.json'):raise ValueError('Ablation result values changed')
            if value['ablation_execution']!=read(out/key/'ablation_execution_receipt.json') or value['job']!=next(j for j in jobs if j['job_id']==key):raise ValueError('Ablation execution/job evidence changed')
        if state['unresolved']:raise ValueError('Unresolved ablation attempt retained; audit required before continuation')
    else:
        out.mkdir(parents=True,exist_ok=False);state=dict(lock=lock,records={},unresolved={},attempts=[])
        write(out/'ABLATION_JOB_MATRIX.json',dict(jobs=jobs,expected=100,selection='All50 frozen physical instances x both information conditions; no method-score selection'))
        write(out/'FULL_M2_REFERENCE_RESULTS.json',references)
        write(out/'PROVENANCE.json',binding)
    runtime=build_runtime(source_runtime,out/'ablation_runtime');bind_runtime_manifest(runtime,state,a.resume);write(out/'state.json',state);error=None
    try:
        if not a.resume:
            from main_analysis import analyse
            analyse(matrix,mainstate['records'],mainstate['unresolved'],out/'main_analysis')
        sys.path.insert(0,str(runtime));from run_check import snapshot
        from world_session import Session
        initial=snapshot(root)
        if initial!=read(package/'PARENT_BINDING.json')['source_model_identity']:raise ValueError('Source/model differs from original main protocol')
        with Session(a.port) as world:
            for job in jobs:
                key=job['job_id']
                if key in state['records'] or key in state['unresolved']:continue
                if any(x['key']==key for x in state['attempts']):raise ValueError('Failed attempt retained; no automatic retry')
                world.idle();stage=out/key;env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                cmd=[sys.executable,str(runtime/'run_ablation_cell.py'),'--root',str(root),'--out',str(stage),'--site',str(frozen.parent/job['case_file']),
                    '--method','M2','--condition',job['condition'],'--port',str(a.port),'--m1-id','T0']
                att=dict(key=key,sealed=False);state['attempts'].append(att);write(out/'state.json',state)
                print('REC_CAND_V5 removal '+key,flush=True)
                with (out/(key+'.log')).open('x') as stream:proc=subprocess.run(cmd,cwd=str(root),env=env,stdout=stream,stderr=subprocess.STDOUT)
                stage.mkdir(exist_ok=True);att.update(sealed=True,returncode=proc.returncode,files=files(stage),log_sha256=sha(out/(key+'.log')));write(out/'state.json',state);world.idle()
                if proc.returncode:raise RuntimeError('Ablation execution/evidence failure preserved; audit before continuation: '+key)
                endpoint=read(stage/'formal_endpoint.json');completion=read(stage/'prescribed_completion.json');receipt=read(stage/'ablation_execution_receipt.json')
                if endpoint['errors'] or not endpoint['endpoint_complete'] or receipt['variant']!='M2_NO_REC_CAND_V5':raise ValueError('Ablation endpoint/mode incomplete')
                state['records'][key]=dict(job=job,endpoint=endpoint,completion=completion,ablation_execution=receipt,ablation_registered=True)
                write(out/'state.json',state);write(out/'summary.json',coverage(jobs,state))
        if snapshot(root)!=initial:raise ValueError('Source/model changed during ablation')
        verify(package,read(package/'MANIFEST.sha256.json'));verify(frozen.parent,q['evidence_files'])
    except Exception as exc:
        if state['attempts']:
            latest=state['attempts'][-1];key=latest['key']
            if latest['sealed'] and key not in state['records'] and key not in state['unresolved']:
                stage=out/key;ep=read(stage/'formal_endpoint.json') if (stage/'formal_endpoint.json').exists() else None
                state['unresolved'][key]=dict(job=next(j for j in jobs if j['job_id']==key),review='EXECUTION_OR_ENDPOINT_UNRESOLVED',
                    raw_endpoint=ep,primary_collision=None,safe_result_assigned=False,requires_review=True,automatic_retry=False)
        error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        write(out/'state.json',state);write(out/'summary.json',coverage(jobs,state,error));print(str(archive(out)),flush=True)
    if error:raise SystemExit(2)

if __name__=='__main__':main()
