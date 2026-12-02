import argparse,json,os,subprocess,sys,uuid,hashlib,re,traceback
from pathlib import Path
from check_full import check
from method_contract import METHODS,audit_mode
from alignment import surface_preflight
from family_review import review as mechanism
from terminal_review import blocked_terminal,timed_out_terminal
from road_occupancy import summary as road_summary
from route_preflight import validate as route_preflight
from event_protocol import event_review
from input_audit import audit
from closeout import review as closeout_review
HERE=Path(__file__).resolve().parent
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def save(p,value):p.write_text(json.dumps(value,indent=2),encoding='utf8')
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--site',required=True);p.add_argument('--method',choices=['M1','M2'],required=True);p.add_argument('--condition',choices=['D200','D600'],required=True);p.add_argument('--port',type=int,default=41000);p.add_argument('--m1-id',choices=['T0'],default='T0');a=p.parse_args()
    root=Path(a.root).resolve();out=Path(a.out).resolve();label=a.method+'_'+a.condition
    subprocess.check_call([sys.executable,str(HERE/'verify_package.py')]);subprocess.check_call([sys.executable,str(HERE/'prepare_methods.py'),'--root',str(root),'--out',str(out),'--site',a.site,'--m1-id',a.m1_id])
    expected_agent=read(HERE/'CHECK_PLAN.json')['staged_agent_sha256']
    if hashlib.sha256((out/'tr_rsu_agent.py').read_bytes()).hexdigest()!=expected_agent:raise RuntimeError('Generated agent differs from accepted server receipt')
    result={};error=None
    try:
        import carla
        c=carla.Client('127.0.0.1',a.port);c.set_timeout(30.)
        if c.get_server_version()!='784d9b9f' or c.get_client_version()!=c.get_server_version():raise RuntimeError('CARLA version mismatch')
        def inventory():return [dict(id=x.id,type=x.type_id) for x in c.get_world().get_actors() if x.type_id.startswith(('vehicle.','walker.','sensor.'))]
        if inventory():raise RuntimeError('Nonempty world before cell')
        case=read(out/'site.json')
        if hashlib.sha256(c.get_world().get_map().to_opendrive().encode()).hexdigest()!=case['opendrive_sha256']:raise RuntimeError('Map identity mismatch')
        expected=read(HERE/'CASE_MANIFEST.json').get(case['candidate_id'])
        if not expected or hashlib.sha256((out/'site.json').read_bytes()).hexdigest()!=expected:raise RuntimeError('Candidate differs from reviewed r3 physical case')
        screen=surface_preflight(c.get_world(),carla,case);save(out/'alignment_surface_preflight.json',screen)
        if screen.get('applicable') and not screen.get('accepted'):raise RuntimeError('Revised RTV corridor screen failed; no method run started')
        cache=HERE/'PUBLISHED_ROUTES'/(case['candidate_id']+'.json')
        route_screen=read(cache) if cache.exists() else route_preflight(root,c.get_world(),carla,case);save(out/'native_route_preflight.json',route_screen)
        if cache.exists() and route_screen.get('case_sha256')!=hashlib.sha256((out/'site.json').read_bytes()).hexdigest():raise ValueError('Published route/case mismatch')
        if not route_screen['accepted']:raise RuntimeError('Native interpolated route leaves intended corridor or backtracks; actors not started')
        save(out/'navigation_route.json',route_screen)
        lock={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()};save(out/'staged_lock.json',lock)
        enabled,mode=METHODS[a.method];env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None)
        delay={'D200':0.2,'D600':0.6}[a.condition]
        env.update(TRUSTRISK_RECOVERY_CANDIDATE='1' if a.method in ('M2','O_CV') else '0',TRUSTRISK_NAV_ROUTE=str(out/'navigation_route.json'),CUDA_LAUNCH_BLOCKING='1',TRUSTRISK_ENABLED=enabled,TRUSTRISK_MODE=mode,TRUSTRISK_METHOD_LABEL=a.method,TRUSTRISK_RSU_DELAY_S=str(delay),TRUSTRISK_RSU_TRACE=str(out/(label+'_timing.jsonl')))
        tag='five_methods_'+uuid.uuid4().hex+'_'+label;resultroot=root/'results'/('results_driving_'+tag)
        from evaluator_capture import launch
        proc,log=launch(root,out,resultroot,['bash',str(out/'eval_bridge.sh'),'0',str(a.port),tag,'0','codriving_local_8_10',''],env)
        end=read(out/(label+'_scene_end.json'));terminal=read(out/(label+'_terminal.json'));reason=terminal.get('reason')
        before=inventory();owned=set(end.get('owned_ids',[]));owned.add(end.get('ego_id'))
        rsu=read(out/(label+'_fixed_rsu.json'));owned.update(x['id'] for x in rsu.get('sensors',[]))
        if any(x['id'] not in owned for x in before):raise RuntimeError('Unrecognized residual actors after evaluator; no automatic deletion')
        world=c.get_world()
        if world.get_settings().synchronous_mode:world.tick()
        else:world.wait_for_tick(10.)
        after=inventory();save(out/'cleanup_verification.json',dict(before_commit=before,after_commit=after,only_verified_after_evaluator_exit=True))
        if after or end.get('cleanup_errors'):raise RuntimeError('Cleanup/restore failed')
        def rr(s):return rows(out/(label+'_'+s+'.jsonl'))
        timing=rr('timing');done=[r for r in timing if r['state']=='INFERENCE_COMPLETED'];delivered=[r for r in timing if r['state']=='DELIVERED'];controls=rr('applied_control');scene=rr('scene');native=rr('native_visibility');perception=rr('perception');models=rr('model_loads');speeds=rr('speed_audit')
        mode_audit=audit_mode(log,a.method)
        if a.method in ('M2','O_CV'):mode_audit['source_semantics']='REC_CAND_V5 development recovery adapter on '+a.method+'; not unchanged historical full'
        delay_receipt=read(out/'delay_execution_receipt.json')
        delay_backend_ok=(delay_receipt.get('method')==a.method and delay_receipt.get('configured_delay_s')==delay
            and delay_receipt.get('actual_environment')==dict(TRUSTRISK_METHOD_LABEL=a.method,TRUSTRISK_ENABLED='1',TRUSTRISK_MODE='perception',
                TRUSTRISK_RECOVERY_CANDIDATE='1' if a.method=='M2' else '0',TRUSTRISK_RSU_DELAY_S=str(delay))
            and '[DELAY_ROBUSTNESS] actual_evaluator_environment verified' in log)
        timing_ok=bool(delivered) and all(abs(r['configured_delay']-delay)<1e-8 and r['queue_age']>=delay-1e-5 and r['sensors'] and all(m['aoi_s']>=r['queue_age']-1e-5 for m in r['sensors']) for r in delivered)
        from startup_review import audit as startup_audit
        startup_report=startup_audit(scene,controls,timing,terminal);save(out/'startup_audit.json',startup_report)
        method_controls=[r for r in controls if r.get('computed_provider')=='METHOD']
        control_ok=not startup_report['errors'] and len(method_controls)==len(done)>0
        native_ok=len(native)==2*len(done) and {r['source'] for r in native}=={'ego','rsu'}
        perception_ok=(len(perception)==len(done) and not any(r.get('nonfinite_paths') for r in perception)) if a.method in ('M1','M2') else len(perception)==0
        m1=rr('m1');expected_m1=read(out/'M1_CONFIG.json');config_ok=all(r['config']==expected_m1 for r in m1)
        if a.method=='M1' and not config_ok:raise RuntimeError('Executed M1 config differs from staged candidate')
        m1_ok=len(m1)==len(done) if a.method=='M1' else len(m1)==0
        official=[]
        for i,f in enumerate(sorted(resultroot.rglob('results.json'))):
            save(out/('evaluator_diagnostic_'+str(i)+'.json'),read(f));official.extend(read(f).get('_checkpoint',{}).get('records',[]))
        graceful=read(out/'native_terminal_receipt.json')
        controlled=bool(reason) and not graceful
        unexpected=[line for line in log.splitlines() if re.match(r'^(?:[\w.]*Error|[\w.]*Exception):',line.strip()) and 'TRUSTRISK_PILOT_TERMINAL:' not in line]
        route_complete=any(str(r.get('status','')).lower()=='completed' for r in official)
        evaluator_blocked=blocked_terminal(official);evaluator_timed_out=timed_out_terminal(official)
        outcome=reason or ('ROUTE_COMPLETED' if route_complete else ('EVALUATOR_BLOCKED' if evaluator_blocked else ('EVALUATOR_TIMEOUT' if evaluator_timed_out else 'EVALUATOR_STOP_REVIEW')))
        locks_ok=all(hashlib.sha256((out/n).read_bytes()).hexdigest()==h for n,h in lock.items())
        navigation=rr('navigation_control')
        nav_ok=len(navigation)==len(done)>0 and len({r['step'] for r in navigation})==len(navigation) and all(r['version']=='NAV_PP_V1' and r['longitudinal_unchanged'] for r in navigation)
        recovery_records=rr('recovery_candidate')
        revision_ok=('[REC_CAND_V5] enabled' in log and bool(recovery_records)) if a.method in ('M2','O_CV') else '[REC_CAND_V5] enabled' not in log
        expected_models={h for _,h in read(HERE/'SOURCE_MODEL_REFERENCE.json')['models']}
        model_ok={r.get('sha256') for r in models}==expected_models
        runtime_checks=dict(delay_backend=delay_backend_ok,recovery_revision=revision_ok,navigation=nav_ok,startup_controls=control_ok,
            mode=mode_audit['mode_verified'],input_timing=timing_ok,native_observers=native_ok,
            perception=perception_ok,m1_records=m1_ok,model_records=bool(models),scene_end=bool(end),
            staged_lock=locks_ok,no_unexpected_errors=not unexpected,
            recognized_end=bool(controlled or graceful or route_complete or evaluator_blocked or evaluator_timed_out),
            not_skipped='Valid results, skip!' not in log,
            evaluator_exit=(controlled or proc.returncode==0),valid_scene=not bool(reason and reason.startswith('INVALID_')))
        route_receipt=read(out/'public_route_install.json')
        runtime_checks['published_route']=route_receipt.get('route_sha256')==hashlib.sha256((out/'navigation_route.json').read_bytes()).hexdigest()
        from initial_state_review import audit as initial_state_audit
        initial_state=initial_state_audit(case,scene,read(out/(label+'_initial_velocity_setup.json')))
        save(out/'initial_state_audit.json',initial_state);runtime_checks['initial_state']=initial_state['verified']
        if 'model_ok' in locals():runtime_checks['model_hashes']=model_ok
        save(out/'runtime_checks.json',dict(checks=runtime_checks,failed=[k for k,v in runtime_checks.items() if not v],mode_audit=mode_audit,subprocess_returncode=proc.returncode))
        valid=all(runtime_checks.values())
        if reason and reason.startswith('INVALID_'):valid=False
        if case.get('online_contract'):
            import online_contract
            binding=online_contract.audit(case,scene);save(out/'online_binding.json',binding)
            if not binding['binding_verified']:raise RuntimeError('Online contract binding mismatch')
        receipts=rr('common_input');completed_receipts=[r for r in receipts if r.get('completed')]
        receipt_ok=len(completed_receipts)==len(done)>0 and len({r['step'] for r in completed_receipts})==len(done) and {r['step'] for r in completed_receipts}=={r['step'] for r in done}
        receipt_ok=receipt_ok and all(r['ego_packets']==1 and r['actual_rsu_packets']==r['delivered_packets'] and not r['drop_active'] for r in completed_receipts)
        if not receipt_ok:raise RuntimeError('Shared fusion input receipts incomplete or inconsistent')
        trigger=next((r for r in scene if r['active']),None)
        save(out/'event_protocol_review.json',event_review(case,scene))
        input_report=audit(case,scene,native,timing,perception,delay,perception_required=a.method in ('M1','M2'));save(out/'input_gate.json',input_report)
        if input_report['errors']:raise RuntimeError('Actual input timing evidence incomplete')
        from event_result_review import reconcile
        event_result=reconcile(official,end,outcome,controlled)
        from formal_metrics import evaluate as formal_evaluate
        endpoint=formal_evaluate(official,end,outcome,graceful,scene,valid)
        save(out/'formal_endpoint.json',endpoint)
        if graceful and endpoint['errors']:raise RuntimeError('Native terminal reconciliation failed: '+str(endpoint['errors']))
        save(out/'event_result_review.json',event_result)
        exposure=mechanism(case,scene,dict(terminal,reason=outcome));save(out/'mechanism_summary.json',exposure)
        result=dict(input_gate=input_report,candidate_id=case['candidate_id'],evaluator_blocked=evaluator_blocked,blocked_is_automatic_safe_hold=False,execution_variant='NAV_PP_V1',navigation_verified=nav_ok,navigation_records=len(navigation),method=a.method,condition=a.condition,family=case['family'],outcome=outcome,evidence_complete=valid,controlled_terminal=controlled,unexpected_errors=unexpected,returncode=proc.returncode,inference_completed=len(done),mode_audit=mode_audit,method_controls_unchanged=control_ok,timing_verified=timing_ok,native_records=len(native),perception_records=len(perception),m1_records=len(m1),speed_audit_records=len(speeds),trigger_observed=trigger is not None,speed_at_trigger_mps=trigger['ego']['speed'] if trigger else None,calibration_speed_mps=case['ego_speed_mps'],target_path_completed=any(r['target_path_completed'] for r in scene),model_loads=models,scene_end=end,cleanup_verified=True,actual_target_detection_coverage='NOT_ESTABLISHED',official_scores_usable=event_result['official_scores_usable'],startup_audit=startup_report,event_evidence=event_result,method_control_authority_scope='Original method objects after fixed staging; computed warmup controls logged separately')
        occupancy=road_summary(rows(out/(label+'_road_occupancy.jsonl')),exposure,end.get('collision_events',[]));save(out/'joint_road_interaction_summary.json',occupancy)
        closeout=closeout_review(case,scene,rows(out/(label+'_road_occupancy.jsonl')),outcome);save(out/'closeout.json',closeout)
        from event_completion import evaluate as event_completion
        prescribed=event_completion(case,scene,rr('road_occupancy'),endpoint);save(out/'prescribed_completion.json',prescribed)
        result['delay_extension_condition']=a.condition
        result['configured_delay_s']=delay
        result['delay_backend_verified']=delay_backend_ok
        result['method_revision']='REC_CAND_V5' if a.method in ('M2','O_CV') else 'UNCHANGED'
        result['recovery_revision_verified']=revision_ok
        result['recovery_candidates_generated']=sum(r.get('generated',False) for r in recovery_records)
        result['recovery_selected_decisions']=sum(r.get('selected_recovery',False) for r in recovery_records if r.get('kind')=='DECISION')
        result['recovery_candidates_ready']=sum(r.get('ready',False) for r in recovery_records)
        result['joint_status']=occupancy['status'];result['outside_driving_sample_count']=len(occupancy['outside_driving_sample_frames']);result['target_moved']=occupancy['cyclist_moved'];result['cyclist_moved']=occupancy['cyclist_moved'] if case['family']=='RTV' else None;result['post_turn_gate_reached']=occupancy['post_turn_gate_reached']
        result['sampled_overlap_count']=len(exposure.get('sampled_overlap_frames',[]))
        result['mechanism_status']=exposure['status'];result['automatic_mechanism_pass']=False
    except Exception as exc:error=repr(exc);(out/'cell_failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        identity=check(root)
        if identity['mismatches']:error=error or 'Original source changed'
        complete=error is None and result.get('evidence_complete',False)
        save(out/'smoke_summary.json',dict(status='METHOD_EVIDENCE_COMPLETE' if complete else 'METHOD_EVIDENCE_INCOMPLETE',results=[result] if result else [],error=error,final_source_identity=identity,G0_G1='NOT_APPROVED',formal_runs=0,execution_variant='NAV_PP_V1',scope='Frozen M1/M2 information-delay extension at 200/600ms; original main and recovery results retained'))
    if not complete:raise SystemExit(2)
if __name__=='__main__':main()
