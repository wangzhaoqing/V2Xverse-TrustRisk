"""Fixed all-instance extension and immutable derived runtime."""
import shutil
from pathlib import Path
from artifact_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent
DELAYS={'D200':0.2,'D600':0.6}

def jobs_and_references(matrix,mainstate):
    source=[j for j in matrix if j['method'] in ['M1','M2']]
    if len(source)!=200 or len({j['candidate_id'] for j in source})!=50:raise ValueError('Expected frozen50 x M1/M2 x C0/C1')
    refs={}
    for j in source:
        v=mainstate['records'].get(j['job_id'])
        if not v or v['job']!=j or not v['endpoint']['endpoint_complete'] or v['endpoint']['errors']:raise ValueError('Original reference unavailable')
        refs[j['job_id']]=v
    jobs=[]
    # The matrix's physical-instance order is preserved; both methods/delays interleaved per instance.
    for original in source:
        if original['condition']!='C0':continue
        for condition,delay in DELAYS.items():
            jobs.append(dict(original,job_id=original['candidate_id']+'_'+original['method']+'_'+condition,
                condition=condition,configured_delay_s=delay,condition_reference_feasible=None,
                original_C0_reference_feasible=original.get('condition_reference_feasible'),
                reference_main_job_ids=[original['candidate_id']+'_'+original['method']+'_'+c for c in ['C0','C1']]))
    if len(jobs)!=200 or len({j['job_id'] for j in jobs})!=200:raise ValueError('Delay matrix mismatch')
    return jobs,refs

def manifest(folder):
    folder=Path(folder)
    write(folder/'MANIFEST.sha256.json',{p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.sha256.json'})

def build_runtime(source,target):
    source=Path(source);target=Path(target);spec=read(HERE/'DELAY_RUNTIME_SPEC.json')
    verify(source,read(source/'MANIFEST.sha256.json'))
    if sha(source/'MANIFEST.sha256.json')!=spec['original_runtime_manifest_sha256']:raise ValueError('Original runtime differs')
    for n,h in spec['original_files'].items():
        if sha(source/n)!=h:raise ValueError('Source runner differs')
    if target.exists():verify(target,read(target/'MANIFEST.sha256.json'));return target
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
    for p in (HERE/'runtime_overlay').iterdir():
        if p.is_file():shutil.copyfile(p,target/p.name)
    for n in ['delay_exec.py','DELAY_RUNTIME_SPEC.json']:shutil.copyfile(HERE/n,target/n)
    changed=[n for n,h in read(source/'MANIFEST.sha256.json').items() if sha(target/n)!=h]
    if changed!=['prepare_methods.py']:raise ValueError('Controller/scorer/scene changed: '+str(changed))
    write(target/'DELAY_RUNTIME_DERIVATION.json',dict(changed_original_files=changed,original_runtime_manifest_sha256=sha(source/'MANIFEST.sha256.json'),
        generated_agent_unchanged=True,original_controller_and_evaluators_unchanged=True,added_runner='run_delay_cell.py'))
    manifest(target);return target

def bind_runtime(runtime,state,resume):
    h=sha(Path(runtime)/'MANIFEST.sha256.json');verify(runtime,read(Path(runtime)/'MANIFEST.sha256.json'))
    if resume and state.get('runtime_manifest_sha256')!=h:raise ValueError('Derived runtime changed during resume')
    state['runtime_manifest_sha256']=h

def coverage(jobs,state,error=None):
    keys={j['job_id'] for j in jobs};valid=set(state['records']);unknown=set(state['unresolved']);attempted={v['key'] for v in state['attempts']}
    if valid&unknown or not(valid|unknown)<=attempted or not attempted<=keys or len(attempted)!=len(state['attempts']):raise ValueError('Invalid result accounting')
    cases={j['candidate_id'] for j in jobs}
    return dict(scope='FROZEN_M1_M2_DELAY_ROBUSTNESS',planned=len(jobs),attempted=len(attempted),valid_completed=len(valid),retained_unresolved=len(unknown),pending=len(keys-attempted),
        fully_paired_physical_instances=sum(all(j['job_id'] in valid for j in jobs if j['candidate_id']==cid) for cid in cases),
        main_reference_runs_reused=200,new_main400_runs=0,new_recovery90_runs=0,thresholds_retuned=False,automatic_retries=0,
        main_unresolved_reclassified=False,error=error,results=list(state['records'].values()),unresolved=list(state['unresolved'].values()))

def validate_resume(out,state,jobs,lock,references):
    out=Path(out)
    if state['lock']!=lock or read(out/'MAIN_M1_M2_REFERENCES.json')!=references:raise ValueError('Resume identity/reference mismatch')
    by={j['job_id']:j for j in jobs};coverage(jobs,state)
    if state['unresolved']:raise ValueError('Unresolved attempt retained; audit required, no automatic retry')
    for att in state['attempts']:
        if not att['sealed'] or att['returncode']!=0 or att['key'] not in state['records']:raise ValueError('Failed/unsealed attempt requires audit')
        verify(out/att['key'],att['files'])
        if sha(out/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Launcher log changed')
    for k,v in state['records'].items():
        if v['job']!=by[k] or v['endpoint']!=read(out/k/'formal_endpoint.json') or v['completion']!=read(out/k/'prescribed_completion.json') or v['delay_execution']!=read(out/k/'delay_execution_receipt.json'):raise ValueError('Prior result changed')
