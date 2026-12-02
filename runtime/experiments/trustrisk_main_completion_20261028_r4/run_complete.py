"""One main-only development batch, then a qualified400 matrix; recovery stays sealed."""
import argparse,os,shutil,subprocess,sys,traceback
from pathlib import Path
from suite_io import read,write,sha,verify,files,archive
from freeze_release import build,manifest
from world_session import Session
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--previous-run',required=True);p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=41000)
    p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--run-main',action='store_true');a=p.parse_args()
    from verify_package import main as check_package
    check_package()
    if not(a.execute and a.exclusive_world):print('Plan: retain recovery90,10 accepted high replacements and8 reserved physical cells; screen2 fixed alternatives for the last RTV slot and finish reserved GHO online references; maximum29 new qualification cells; main400 only if qualified.');return
    root=Path(a.root).resolve();previous=Path(a.previous_run).resolve();out=Path(a.out).resolve();lock=dict(package=sha(HERE/'MANIFEST.sha256.json'),root=str(root),previous=str(previous),port=a.port,run_main=a.run_main)
    from main_parent import verify_parent,import_records
    verify_parent(previous,root)
    if a.resume:
        state=read(out/'state.json')
        if state['lock']!=lock:raise ValueError('Resume identity mismatch')
        for att in state['attempts']:
            if not att['sealed']:raise ValueError('Interrupted unsealed attempt; preserve for review')
            verify(out/att['key'],att['files'])
            if sha(out/(att['key']+'.log'))!=att['log_sha256']:raise ValueError('Launcher log changed')
        for v in state['records'].values():
            if read(out/v['stage']/v['report_file'])!=v['report']:raise ValueError('Cached report changed')
            if v.get('files'):verify(out/v['stage'],v['files'])
        recovery=read(out/'RECOVERY_QUALIFICATION_MERGED.json')
    else:
        out.mkdir(parents=True,exist_ok=False);state=dict(lock=lock,attempts=[],records={},errors=[],main_replacements={},heldout=None)
        recovery=import_records(previous,out,state);write(out/'RECOVERY_QUALIFICATION_MERGED.json',recovery)
    write(out/'state.json',state);fatal=None;freeze=None;formal=None
    try:
        frozen=out/'freeze/MAIN_QUALIFICATION.json'
        if a.resume and a.run_main and frozen.exists() and read(frozen).get('ready') is True:
            from run_matrix_v2 import validate as validate_frozen_main
            validate_frozen_main(frozen,'main');freeze=read(out/'freeze/FREEZE_REPORT.json')
            print('Resuming sealed main matrix; qualification and routes remain unchanged.',flush=True)
        else:
            with Session(a.port) as world:
                import carla
                def run(key,command,report_file,prepare=None):
                    if key in state['records']:return state['records'][key]['report']
                    if any(v['key']==key for v in state['attempts']):return None
                    if len(state['attempts'])>=29:raise RuntimeError('Outer qualification launch budget exhausted')
                    world.idle();folder=out/key;att=dict(key=key,sealed=False);state['attempts'].append(att);write(out/'state.json',state)
                    print('Main qualification '+key,flush=True)
                    env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                    code=2;error=None
                    try:
                        if prepare:prepare(folder)
                        with (out/(key+'.log')).open('x') as stream:proc=subprocess.run(command(folder),cwd=str(root),env=env,stdout=stream,stderr=subprocess.STDOUT)
                        code=proc.returncode
                    except Exception as exc:
                        error=repr(exc)
                        if not(out/(key+'.log')).exists():(out/(key+'.log')).write_text(traceback.format_exc(),encoding='utf8')
                    if not folder.exists():folder.mkdir()
                    att.update(sealed=True,returncode=code,files=files(folder),log_sha256=sha(out/(key+'.log')))
                    if code or not(folder/report_file).exists():
                        state['errors'].append(dict(key=key,returncode=code,error=error or 'Execution/evidence failure retained; no automatic retry'));write(out/'state.json',state);world.idle();return None
                    report=read(folder/report_file);state['records'][key]=dict(stage=key,report_file=report_file,report=report);write(out/'state.json',state);world.idle();return report

                def runtime(casefile,delay):
                    cid=read(casefile)['candidate_id'];rt=out/'reference_runtimes'/(cid+('_delay' if delay else '_base'))
                    if not rt.exists():
                        shutil.copytree(HERE/'reference_runtime',rt,ignore=shutil.ignore_patterns('__pycache__','cases'))
                        write(rt/'CASE_MANIFEST.json',{cid:sha(casefile)});write(rt/'REFERENCE_MODE.json',dict(mode='REFERENCE',extra_response_delay_s=.4 if delay else 0.));manifest(rt)
                    return rt

                def live(key,casefile,delay):
                    rt=runtime(casefile,delay)
                    cmd=lambda f:[sys.executable,str(HERE/'live_latency.py'),'--runtime',str(rt),'--root',str(root),'--out',str(f),'--site',str(casefile),'--port',str(a.port)]+([] if delay else ['--baseline'])
                    return run(key,cmd,'report.json',lambda f:f.mkdir())

                def physical(key,casefile,mode):
                    def prepare(f):
                        f.mkdir()
                        for src in (HERE/'risk_runtime').iterdir():
                            if src.is_file() and (src.suffix=='.py' or src.name=='Town05_geometry.xodr'):shutil.copyfile(src,f/src.name)
                        shutil.copyfile(casefile,f/'site.json');write(f/'PHYSICS_JOB.json',dict(mode=mode))
                    return run(key,lambda f:[sys.executable,str(f/'probe_candidate.py'),'--port',str(a.port)],'report.json',prepare)

                # Retain the reserve selected before the preceding physical probes.
                reserved=out/'selected_reserved.json'
                if not reserved.exists() or not(out/'RESERVED_SELECTION.json').exists():raise ValueError('Sealed reserved selection missing; no replacement search')

                # Joint physical prefilters, then model references, across all families.
                from materialize_pending import materialize
                bank=materialize(world.client.get_world(),carla,out)
                family_order={'ULT':0,'IVI':1,'CUT':2,'RTV':3}
                chosen_slots=state['main_replacements']
                for variant in ['A','B']:
                    candidates=sorted([v for v in bank if v['variant']==variant and v['slot'] not in chosen_slots],key=lambda v:(v['candidate_id'].split('_')[1],family_order[v['family']]))
                    admitted=[]
                    for item in candidates:
                        cid=item['candidate_id'];casefile=out/item['file']
                        coast=physical('phy_'+cid+'_coast_r0',casefile,'coast')
                        if not coast or not coast['execution_complete'] or not coast['target_contact_callbacks']:continue
                        base=physical('phy_'+cid+'_reference_r0',casefile,'reference')
                        if base and base['execution_complete'] and base['risk_outcome']=='CLEAN_DELAYED_REFERENCE':admitted.append(item)
                    for item in admitted:
                        cid=item['candidate_id'];casefile=out/item['file'];baselines=[]
                        for repeat in range(3):
                            report=live('baseline_'+cid+'_r'+str(repeat),casefile,False)
                            if not report or not report['information_reference']['physical_reference_succeeded']:break
                            baselines.append(report)
                        if len(baselines)!=3:continue
                        delayed=[]
                        for repeat in range(3):
                            report=live('risk_'+cid+'_r'+str(repeat),casefile,True)
                            if not report or report['risk_outcome']!='TARGET_CONTACT_WITH_DELAYED_REFERENCE':break
                            delayed.append(report)
                        if len(delayed)!=3:continue
                        coasts=[state['records']['phy_'+cid+'_coast_r0']['report']]
                        for repeat in [1,2]:
                            report=physical('phy_'+cid+'_coast_r'+str(repeat),casefile,'coast')
                            if report and report['execution_complete'] and report['target_contact_callbacks']:coasts.append(report)
                        if len(coasts)!=3:continue
                        rt=runtime(casefile,False);key='baseline_'+cid+'_C1'
                        c1=run(key,lambda f:[sys.executable,str(rt/'run_input_cell.py'),'--root',str(root),'--out',str(f),'--site',str(casefile),'--method','B_PHY','--condition','C1','--port',str(a.port),'--m1-id','T0'],'smoke_summary.json')
                        if not c1 or not c1.get('results') or not c1['results'][0].get('evidence_complete'):continue
                        target=out/'selected_cases'/(cid+'.json');target.parent.mkdir(exist_ok=True);shutil.copyfile(casefile,target)
                        chosen_slots[item['slot']]=dict(case_file=target.relative_to(out).as_posix(),physical_qualified=True,
                            condition_feasibility=dict(C0=True,C1=bool(c1['results'][0]['information_reference']['physical_reference_succeeded'])),
                            proof=dict(selection='First preregistered A/B candidate meeting independent repeated reference criteria; no tested-method results read',source_slot=item['slot'],source_case_sha256=read(casefile)['source_case_sha256'],coast_physics=coasts,current_C0_baselines=baselines,current_C0_delayed=delayed,C1_reference=c1['results'][0],initial_velocity_protocol=read(casefile)['initial_velocity_setup']))
                        write(out/'state.json',state)

                # Q05 is complete: all three risk repeats are imported, never relaunched.
                if any('risk_GHO_Q05_r'+str(i) not in state['records'] for i in range(3)):raise ValueError('Q05 reuse seal missing')

                if reserved.exists():
                    candidate=read(reserved);import carla
                    pose=candidate['rsu_camera'];wp=world.client.get_world().get_map().get_waypoint(carla.Location(x=pose['x'],y=pose['y'],z=0.),project_to_road=False,lane_type=carla.LaneType.Any)
                    if wp and str(wp.lane_type) in ['Shoulder','Sidewalk']:
                        rt=out/'reserved_runtime'
                        if not rt.exists():
                            shutil.copytree(HERE/'heldout_runtime',rt,ignore=shutil.ignore_patterns('__pycache__'))
                            write(rt/'cases/GHO_LAYOUT_01.json',candidate);entries=read(rt/'CANDIDATES.json');entries[0]['sha256']=sha(rt/'cases/GHO_LAYOUT_01.json');write(rt/'CANDIDATES.json',entries);manifest(rt)
                        ph=run('heldout_physical',lambda f:[sys.executable,str(rt/'run_physics.py'),'--port',str(a.port),'--out',str(f),'--execute','--exclusive-world'],'summary.json')
                        if ph and ph['physical_repeat_qualified_count']==1:
                            c=read(out/'heldout_physical/GHO_LAYOUT_01_aligned.json');c.update(candidate_id='GHO_HOLDOUT_01',case_id='GHO_HOLDOUT_01',formal_slot_replaces='GHO_Q11')
                            from reference_tail import extend_or_record
                            c=extend_or_record(world.client.get_world(),carla,c,out,state)
                            if c is not None:
                                casefile=out/'selected_cases/GHO_HOLDOUT_01.json';write(casefile,c)
                                held=state['heldout'] or dict(qualified_case=casefile.relative_to(out).as_posix(),live={})
                                for mode in ['COAST','REFERENCE']:
                                    rt=out/('reserved_live_'+mode)
                                    if not rt.exists():
                                        shutil.copytree(HERE/'reference_runtime',rt,ignore=shutil.ignore_patterns('__pycache__','cases'));write(rt/'CASE_MANIFEST.json',dict(GHO_HOLDOUT_01=sha(casefile)));write(rt/'REFERENCE_MODE.json',dict(mode=mode));manifest(rt)
                                    for condition in ['C0','C1']:
                                        key='heldout_live_'+mode.lower()+'_'+condition
                                        result=run(key,lambda f,rt=rt,condition=condition:[sys.executable,str(rt/'run_input_cell.py'),'--root',str(root),'--out',str(f),'--site',str(casefile),'--method','B_PHY','--condition',condition,'--port',str(a.port),'--m1-id','T0'],'smoke_summary.json')
                                        if result and result.get('results') and result['results'][0].get('evidence_complete'):
                                            v=result['results'][0];held['live'].setdefault(condition,{})[mode.lower()]=dict(stage=key,report=v)
                                            if mode=='REFERENCE':held['live'][condition]['reference_clean']=v['information_reference']['physical_reference_succeeded']
                                from risk_rules import paired_prefix,rows
                                if all(set(held['live'].get(c,{}))>={'coast','reference'} for c in ['C0','C1']):
                                    for condition in ['C0','C1']:
                                        v=held['live'][condition];frame=(v['reference']['report']['information_reference'].get('first_reference_action') or {}).get('frame')
                                        prefix=paired_prefix(rows(out/v['reference']['stage']/('B_PHY_'+condition+'_scene.jsonl')),rows(out/v['coast']['stage']/('B_PHY_'+condition+'_scene.jsonl')),frame)
                                        held['live'][condition]['prefix_verified']=prefix['verified'];write(out/('heldout_reference_prefix_'+condition+'.json'),prefix)
                                    state['heldout']=held;write(out/'state.json',state)
                                    if held['live']['C0']['reference_clean']:
                                        for repeat in range(3):live('risk_GHO_HOLDOUT_01_r'+str(repeat),casefile,True)

                # Keep79 accepted public route screens; screen only new case identities.
                routes=out/'published_routes';routes.mkdir(exist_ok=True)
                for source in (previous/'published_routes').glob('*.json'):shutil.copyfile(source,routes/source.name)
                sys.path.insert(0,str(HERE/'methods'));from route_preflight import validate as route_check
                reused_route_count=len(list(routes.glob('*.json')))
                newcases=[out/v['case_file'] for v in state['main_replacements'].values()]
                if state['heldout']:newcases.append(out/state['heldout']['qualified_case'])
                route_errors=[]
                for casefile in newcases:
                    case=read(casefile);existing=routes/(case['candidate_id']+'.json')
                    if existing.exists() and read(existing).get('accepted') and read(existing).get('case_sha256')==sha(casefile):continue
                    world.idle()
                    try:
                        screen=route_check(root,world.client.get_world(),carla,case);screen['case_sha256']=sha(casefile)
                        if screen['accepted']:write(routes/(case['candidate_id']+'.json'),screen)
                    except Exception as exc:route_errors.append(dict(candidate_id=case['candidate_id'],error=repr(exc)))
                write(out/'NEW_ROUTE_SCREEN.json',dict(errors=route_errors,previous_routes_reused=reused_route_count,retained_replacement_routes_not_rerun=True,actors_spawned=0))
                check_package();freeze=build(out,state,recovery,state['heldout'])
                # Do not relabel the archived recovery90 as runs of this actor revision.
                freeze['recovery_ready']=False;freeze['recovery_archived_completed']=90;write(out/'freeze/FREEZE_REPORT.json',freeze)
                write(out/'freeze/RECOVERY_QUALIFICATION.json',dict(scope='ARCHIVED_RECOVERY90',ready=False,source=str(previous/'freeze/RECOVERY_QUALIFICATION.json'),rerun_authorized=False))
        if a.run_main and freeze['main_ready']:
            folder=out/'formal_main';command=[sys.executable,str(HERE/'run_matrix_v2.py'),'--root',str(root),'--out',str(folder),'--scope','main','--qualification',str(out/'freeze/MAIN_QUALIFICATION.json'),'--port',str(a.port),'--execute','--exclusive-world']
            if folder.exists():command.append('--resume')
            print('All main gates passed; beginning registered400 matrix. Recovery90 remains sealed.',flush=True)
            with (out/'formal_main_launcher.log').open('a') as log:
                proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True,bufsize=1)
                for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                proc.wait()
            formal=read(folder/'summary.json') if (folder/'summary.json').exists() else dict(status='LAUNCH_FAILED')
        from analyse_release import analyse
        analyse(out)
    except Exception as exc:fatal=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        try:
            from run_check import snapshot
            final_identity=snapshot(root)
            unchanged=final_identity==read(HERE/'PARENT_BINDING.json')['source_model_identity']
            write(out/'FINAL_SOURCE_MODEL_RECEIPT.json',dict(identity=final_identity,source_and_models_unchanged=unchanged))
            if not unchanged:fatal=fatal or 'Source/model identity changed during batch'
        except Exception as exc:fatal=fatal or ('Final source verification failed: '+repr(exc))
        write(out/'state.json',state);write(out/'summary.json',dict(fatal_error=fatal,execution_errors=state['errors'],new_outer_attempts=len(state['attempts']),maximum_qualification_cells=29,
            recovery=dict(completed=90,new_runs=0,status='SEALED_PRECEDING_VERSION'),replacements=state['main_replacements'],freeze=freeze,
            formal_main=None if formal is None else {k:v for k,v in formal.items() if k!='results'},method_policies_retuned=False,automatic_retries=0))
        print(str(archive(out)),flush=True)
    if fatal:raise SystemExit(2)

if __name__=='__main__':main()
