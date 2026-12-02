"""One fixed implemented-mechanism toggle; no selection by main performance."""
import shutil
from pathlib import Path
from artifact_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent
VARIANT='M2_NO_REC_CAND_V5'

def jobs_and_references(matrix,state):
    jobs=[];references={}
    for original in matrix:
        if original['method']!='M2':continue
        key=original['job_id'];reference=state['records'].get(key)
        if reference is None or reference['job']!=original or reference['endpoint']['errors']:raise ValueError('Full M2 reference incomplete')
        job=dict(original,source_main_job_id=key,variant=VARIANT,job_id=original['candidate_id']+'_'+VARIANT+'_'+original['condition'])
        jobs.append(job);references[job['job_id']]=reference
    if len(jobs)!=100 or len({j['candidate_id'] for j in jobs})!=50:raise ValueError('Ablation must cover every frozen physical instance and both conditions')
    return jobs,references

def manifest(folder):
    write(Path(folder)/'MANIFEST.sha256.json',{p.relative_to(folder).as_posix():sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.sha256.json'})

def build_runtime(source,target):
    source=Path(source);target=Path(target)
    if target.exists():
        verify(target,read(target/'MANIFEST.sha256.json'));return target
    verify(source,read(source/'MANIFEST.sha256.json'));spec=read(HERE/'RUNTIME_PATCH_SPEC.json')
    for name,h in spec['original_files'].items():
        if sha(source/name)!=h:raise ValueError('Ablation source anchor differs')
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
    for f in (HERE/'runtime_overlay').iterdir():
        if f.is_file():shutil.copyfile(f,target/f.name)
    shutil.copyfile(HERE/'ablation_exec.py',target/'ablation_exec.py')
    write(target/'ABLATION_VARIANT.json',dict(variant=VARIANT,recovery_candidate_sha256=sha(source/'recovery_candidate.py'),
        original_runtime_manifest_sha256=sha(source/'MANIFEST.sha256.json'),native_decision_recovery_other_than_REC_CAND_V5_retained=True))
    changed=[]
    for name,h in read(source/'MANIFEST.sha256.json').items():
        if sha(target/name)!=h:changed.append(name)
    if changed!=['prepare_methods.py']:raise ValueError('Unexpected original runtime module changed: '+str(changed))
    write(target/'ABLATION_RUNTIME_DERIVATION.json',dict(original_runtime_manifest_sha256=sha(source/'MANIFEST.sha256.json'),
        changed_original_files=changed,added_runner='run_ablation_cell.py',original_controller_modules_changed=False,
        generated_agent_unchanged=True,variant=VARIANT))
    manifest(target);return target

def coverage(jobs,state,error=None):
    keys={j['job_id'] for j in jobs};valid=set(state['records']);unknown=set(state['unresolved'])
    if valid&unknown or not(valid|unknown)<=keys:raise ValueError('Ablation accounting mismatch')
    cases={j['candidate_id'] for j in jobs}
    paired=sum(all(j['job_id'] in valid for j in jobs if j['candidate_id']==cid) for cid in cases)
    attempted={a['key'] for a in state['attempts']}
    if len(attempted)!=len(state['attempts']) or not attempted<=keys:raise ValueError('Duplicate/unknown attempted ablation job')
    return dict(scope='REC_CAND_V5_REMOVAL_ABLATION',variant=VARIANT,planned=len(jobs),attempted=len(attempted),
        valid_completed=len(valid),retained_unresolved=len(unknown),pending=len(keys-attempted),fully_paired_physical_instances=paired,
        full_M2_reference_runs_reused=100,new_full_M2_runs=0,main_matrix_modified=False,main_unresolved_reclassified=False,
        new_recovery90_runs=0,automatic_retries=0,thresholds_retuned=False,error=error,
        results=list(state['records'].values()),unresolved=list(state['unresolved'].values()),
        interpretation='Ablates only additional REC_CAND_V5 append/gate/selection hooks; not every native recovery behavior. No contribution claimed before paired outcomes.')

def bind_runtime_manifest(runtime,state,resume):
    runtime=Path(runtime);digest=sha(runtime/'MANIFEST.sha256.json')
    if resume and state.get('runtime_manifest_sha256')!=digest:raise ValueError('Derived runtime identity changed during resume')
    verify(runtime,read(runtime/'MANIFEST.sha256.json'))
    state['runtime_manifest_sha256']=digest
