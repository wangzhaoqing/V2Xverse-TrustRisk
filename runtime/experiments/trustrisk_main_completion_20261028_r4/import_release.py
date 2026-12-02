"""Read-only acceptance of the exact preceding release, without failed retries."""
import shutil
from pathlib import Path
from suite_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent


def accept(previous):
    previous=Path(previous).resolve();binding=read(HERE/'RELEASE_PARENT.json')
    for name,digest in binding['pins'].items():
        if sha(previous/name)!=digest:raise ValueError('Release receipt identity changed: '+name)
    verify(previous,read(previous/'EVIDENCE.sha256.json'))
    old=read(previous/'state.json');formal=read(previous/'formal_recovery/state.json')
    if len(formal['records'])!=39:raise ValueError('Expected exact39 completed preceding jobs')
    for att in old['attempts']:
        if not att['sealed']:raise ValueError('Unsealed prior qualification attempt')
        verify(previous/att['key'],att['files'])
        if sha(previous/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Prior launcher changed')
    for att in formal['attempts']:
        if not att['sealed']:raise ValueError('Unsealed prior formal attempt')
        verify(previous/'formal_recovery'/att['key'],att['files'])
        if sha(previous/'formal_recovery'/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Prior formal launcher changed')
    return old,formal


def qualification(previous,out,state):
    old,formal=accept(previous)
    reused=[]
    for key,record in old['records'].items():
        if not key.startswith(('risk_','cyclist_')):continue
        att=next(a for a in old['attempts'] if a['key']==key)
        if att['returncode']!=0:raise ValueError('Failed record cannot be imported')
        shutil.copytree(previous/key,out/key)
        shutil.copyfile(previous/(key+'.log'),out/(key+'.log'))
        state['records'][key]=record;state['attempts'].append(att);reused.append(key)
    shutil.copytree(previous/'reused_recovery',out/'reused_recovery')
    write(out/'RELEASE_IMPORT.json',dict(source=str(previous),source_state_sha256=sha(previous/'state.json'),
        qualification_jobs_reused=reused,formal_jobs_reusable=list(formal['records']),
        rejected_attempts_retained_at_source=[a['key'] for a in old['attempts'] if a['returncode']],
        failed_formal_attempt_retained='R2A_F04_M1_C0',old_results_overwritten=False))
    write(out/'state.json',state)


def formal_records(previous,out,matrix,runtime):
    _,state=accept(previous);jobs={j['job_id']:j for j in matrix};oldruntime=previous/'freeze/runtime'
    lock=read(HERE/'METHOD_LOCK.json')
    for name,h in lock['modules'].items():
        if sha(oldruntime/name)!=h or sha(runtime/name)!=h:raise ValueError('Decision/scenario version differs; cannot reuse39')
    records={}
    for key,value in state['records'].items():
        if value['job']!=jobs.get(key) or value['endpoint']['errors']:raise ValueError('Prior job binding/endpoint mismatch')
        original=previous/'formal_recovery'/key
        screen=read(original/'native_route_preflight.json')
        if not screen['accepted']:raise ValueError('Cannot reuse an unscreened route')
        current=read(runtime/'PUBLISHED_ROUTES'/(value['job']['candidate_id']+'.json'))
        if current['gps_route']!=screen['gps_route'] or current['route']!=screen['route']:raise ValueError('Reused job public route changed')
        records[key]=value
    write(out/'IMPORTED39.json',dict(source=str(previous/'formal_recovery'),state_sha256=sha(previous/'formal_recovery/state.json'),
        records=records,model_reruns=0,failed_prior_attempt_not_relabelled=True))
    return records


def route_batch(root,previous,out,world,port):
    import sys
    sys.path.insert(0,str(HERE/'methods'))
    import carla
    from route_preflight import validate
    cases={r['candidate_id']:HERE/'methods'/r['case_file'] for r in read(HERE/'INSTANCE_REUSE_50.json')['records'] if r['candidate_id']!='GHO_Q11'}
    cases.update({r['candidate_id']:HERE/r['case_file'] for r in read(HERE/'RECOVERY_30.json')['instances']})
    if (out/'selected_cases/GHO_HOLDOUT_01.json').exists():cases['GHO_HOLDOUT_01']=out/'selected_cases/GHO_HOLDOUT_01.json'
    prior=read(previous/'formal_recovery/state.json')['records'];cache={}
    for key,r in prior.items():
        cid=r['job']['candidate_id'];screen=read(previous/'formal_recovery'/key/'native_route_preflight.json')
        if cid in cache and cache[cid]!=screen:raise ValueError('Old methods did not share an identical public route')
        cache[cid]=screen
    records=[];target=out/'published_routes';target.mkdir(exist_ok=True)
    for cid,path in sorted(cases.items()):
        case=read(path)
        world.idle()
        try:
            if cid in cache:
                screen=cache[cid].copy();screen.update(route_origin='EXACT_ACCEPTED_PRECEDING_NATIVE_ROUTE',map_sha256=case['opendrive_sha256'],sparse_endpoints=[case['ego_route'][0],case['ego_route'][-1]])
            else:screen=validate(root,world.client.get_world(),carla,case)
            if not screen['accepted']:raise ValueError('Public route rejected')
            screen['case_sha256']=sha(path)
            write(target/(cid+'.json'),screen)
            records.append(dict(candidate_id=cid,accepted=True,origin=screen['route_origin'],path_sha256=sha(target/(cid+'.json'))))
        except Exception as exc:records.append(dict(candidate_id=cid,accepted=False,error=repr(exc)))
    write(out/'PUBLIC_ROUTE_BATCH.json',dict(records=records,actor_spawns=0,method_results_used=False))
    return records
