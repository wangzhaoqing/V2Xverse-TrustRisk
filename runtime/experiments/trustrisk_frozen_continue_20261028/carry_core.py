"""Frozen matrix bookkeeping. Unresolved evidence is never a collision zero."""
import copy,hashlib,json
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify(folder,hashes):
    folder=Path(folder).resolve()
    for name,h in hashes.items():
        p=(folder/name).resolve()
        if folder not in p.parents or not p.is_file() or sha(p)!=h:raise ValueError('Missing/changed evidence: '+name)
def rows(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()]

def partition(matrix,records,unresolved):
    keys=[j['job_id'] for j in matrix];known=set(keys)
    if len(keys)!=len(known) or set(records)&set(unresolved) or not(set(records)|set(unresolved))<=known:raise ValueError('Duplicate/unknown matrix accounting')
    return [j for j in matrix if j['job_id'] not in records and j['job_id'] not in unresolved]

def target_terminal_review(stage,job):
    stage=Path(stage);label=job['method']+'_'+job['condition']
    smoke=read(stage/'smoke_summary.json');result=(smoke.get('results') or [{}])[0]
    runtime=read(stage/'runtime_checks.json');checks=runtime.get('checks',{})
    end=read(stage/(label+'_scene_end.json'));endpoint=read(stage/'formal_endpoint.json')
    terminal=end.get('terminal') or {};events=terminal.get('events',[])
    eligible=bool(smoke.get('error') is None and result.get('cleanup_verified') and
        terminal.get('reason')=='INVALID_TARGET_COLLISION' and runtime.get('failed')==['valid_scene'] and
        checks and checks.get('valid_scene') is False and all(v for k,v in checks.items() if k!='valid_scene') and
        events and all(e.get('role')=='target' and str(e.get('other_type','')).startswith('static.') for e in events) and
        endpoint.get('collision') is None and endpoint.get('endpoint_complete') is False)
    scene=rows(stage/(label+'_scene.jsonl'));active=[r for r in scene if not r['staging']]
    overlaps=[r['frame'] for r in active if r['sampled_obb_overlap']]
    return dict(job=job,source_stage=str(stage),review='UNRESOLVED_TARGET_CONTACT_TERMINAL',
        eligible_to_continue_other_jobs=eligible,primary_collision=None,
        raw_endpoint=endpoint,runtime_failed_checks=runtime.get('failed'),terminal=terminal,
        sampled_overlap_frames=overlaps,target_height_min_m=min([r['target']['z'] for r in active] or [0.]),
        safe_result_assigned=False,independent_infrastructure_cause_established=False,
        original_attempt_preserved=True,automatic_retry=False,
        source_hashes={n:sha(stage/n) for n in ['formal_endpoint.json','smoke_summary.json','runtime_checks.json',label+'_scene.jsonl',label+'_scene_end.json']},
        scope='Preserve unknown native endpoint and observed overlap; no causal independence or safe outcome inferred. Continue distinct unattempted frozen jobs only.')

def import_parent(parent,matrix):
    parent=Path(parent);old=read(parent/'formal_main/state.json');by={j['job_id']:j for j in matrix}
    attempted=[a['key'] for a in old['attempts']]
    if attempted!=[j['job_id'] for j in matrix[:len(attempted)]]:raise ValueError('Parent attempt order differs from frozen matrix')
    if any(not a['sealed'] for a in old['attempts']):raise ValueError('Unsealed parent attempt retained; audit required')
    records=copy.deepcopy(old['records']);unresolved={}
    for key,v in records.items():
        if v['job']!=by[key] or v['endpoint']['errors'] or not v['endpoint']['endpoint_complete']:raise ValueError('Parent completed record differs from frozen job/endpoint')
    for att in old['attempts']:
        if att['key'] in records:continue
        key=att['key'];review=target_terminal_review(parent/'formal_main'/key,by[key])
        if not review['eligible_to_continue_other_jobs']:raise ValueError('Unreviewed parent failure; no automatic skip: '+key)
        unresolved[key]=review
    return records,unresolved,partition(matrix,records,unresolved)

def summary(matrix,state,error=None):
    pending=partition(matrix,state['records'],state['unresolved']);instances={j['candidate_id'] for j in matrix}
    complete=sum(all(j['job_id'] in state['records'] for j in matrix if j['candidate_id']==cid) for cid in instances)
    return dict(scope='main',planned=len(matrix),attempted=len(state['records'])+len(state['unresolved']),
        valid_completed=len(state['records']),retained_unresolved=len(state['unresolved']),pending=len(pending),
        fully_paired_instances=complete,planned_instances=len(instances),error=error,
        frozen_matrix_all_attempted=not pending,all_primary_endpoints_complete=not pending and not state['unresolved'],
        imported_valid_completed=state['imported_valid_count'],imported_unresolved=state['imported_unresolved_count'],
        automatic_retries=0,scenes_modified=False,methods_retuned=False,
        missing_collisions_imputed_as_zero=False,all_method_failures_retained=True,
        results=list(state['records'].values()),unresolved=list(state['unresolved'].values()),
        inference_comparison_ready=not pending and not state['unresolved'])

def verify_carry_values(parent,matrix,state,out):
    original,unknown,_=import_parent(parent,matrix)
    if any(state['records'].get(k)!=v for k,v in original.items()):raise ValueError('Imported original result values changed')
    if any(state['unresolved'].get(k)!=v for k,v in unknown.items()):raise ValueError('Original unresolved evidence changed/reclassified')
    if any(not v.get('eligible_to_continue_other_jobs') for v in state['unresolved'].values()):raise ValueError('Different unresolved failure still needs review')
    for att in state['attempts']:
        key=att['key'];folder=Path(out)/key
        if key in state['records']:
            value=state['records'][key]
            if value['endpoint']!=read(folder/'formal_endpoint.json') or value['completion']!=read(folder/'prescribed_completion.json'):raise ValueError('Continuation result differs from raw reports')
        elif key in state['unresolved']:
            if state['unresolved'][key]!=target_terminal_review(folder,state['unresolved'][key]['job']):raise ValueError('Continuation unresolved evidence changed')
        else:raise ValueError('Sealed attempt lacks reviewed outcome; no automatic retry')
