import argparse,json,os,subprocess,sys,uuid,hashlib,re,traceback
from pathlib import Path
from check_full import check
from independent_evaluator import evaluate
from method_contract import METHODS,audit_mode
from terminal_review import blocked_terminal,timed_out_terminal
from route_preflight import validate as route_preflight
HERE=Path(__file__).resolve().parent
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def save(p,value):p.write_text(json.dumps(value,indent=2),encoding='utf8')
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--site',required=True);p.add_argument('--method',choices=['M0','M1','M2'],required=True);p.add_argument('--condition',choices=['C0'],required=True);p.add_argument('--port',type=int,default=41000);p.add_argument('--m1-id',choices=['T0'],default='T0');a=p.parse_args()
    root=Path(a.root).resolve();out=Path(a.out).resolve();label=a.method+'_'+a.condition
    subprocess.check_call([sys.executable,str(HERE/'verify_package.py')]);subprocess.check_call([sys.executable,str(HERE/'prepare_methods.py'),'--root',str(root),'--out',str(out),'--site',a.site,'--m1-id',a.m1_id])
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
        if not expected or hashlib.sha256((out/'site.json').read_bytes()).hexdigest()!=expected:raise RuntimeError('Recovery candidate identity mismatch')
        cache=HERE/'PUBLISHED_ROUTES'/(case['candidate_id']+'.json')
        route_screen=read(cache) if cache.exists() else route_preflight(root,c.get_world(),carla,case);save(out/'native_route_preflight.json',route_screen)
        if cache.exists() and route_screen.get('case_sha256')!=hashlib.sha256((out/'site.json').read_bytes()).hexdigest():raise ValueError('Published route/case mismatch')
        if not route_screen['accepted']:raise RuntimeError('Native interpolated route leaves intended corridor or backtracks; actors not started')
        save(out/'navigation_route.json',route_screen)
        lock={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()};save(out/'staged_lock.json',lock)
        enabled,mode=METHODS[a.method];env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None)
        delay=0. if a.condition=='C0' else .4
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
        timing=rr('timing');done=[r for r in timing if r['state']=='INFERENCE_COMPLETED'];delivered=[r for r in timing if r['state'] in ('DELIVERED','DROPPED_RSU')];controls=rr('applied_control');scene=rr('scene');native=rr('native_visibility');perception=rr('perception');models=rr('model_loads');speeds=rr('speed_audit')
        mode_audit=audit_mode(log,a.method)
        if a.method in ('M2','O_CV'):mode_audit['source_semantics']='REC_CAND_V5 development recovery adapter on '+a.method+'; not unchanged historical full'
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
        runtime_checks=dict(recovery_revision=revision_ok,navigation=nav_ok,startup_controls=control_ok,
            mode=mode_audit['mode_verified'],input_timing=timing_ok,native_observers=native_ok,
            perception=perception_ok,m1_records=m1_ok,model_records=bool(models),scene_end=bool(end),
            staged_lock=locks_ok,no_unexpected_errors=not unexpected,
            recognized_end=bool(controlled or graceful or route_complete or evaluator_blocked or evaluator_timed_out),
            not_skipped='Valid results, skip!' not in log,
            evaluator_exit=(controlled or proc.returncode==0),valid_scene=not bool(reason and reason.startswith('INVALID_')))
        route_receipt=read(out/'public_route_install.json')
        runtime_checks['published_route']=route_receipt.get('route_sha256')==hashlib.sha256((out/'navigation_route.json').read_bytes()).hexdigest()
        if 'model_ok' in locals():runtime_checks['model_hashes']=model_ok
        save(out/'runtime_checks.json',dict(checks=runtime_checks,failed=[k for k,v in runtime_checks.items() if not v],mode_audit=mode_audit,subprocess_returncode=proc.returncode))
        valid=all(runtime_checks.values())
        if reason and reason.startswith('INVALID_'):valid=False
        receipts=rr('common_input');completed_receipts=[r for r in receipts if r.get('completed')]
        by_step={r['step']:r for r in completed_receipts}
        receipt_ok=len(completed_receipts)==len(done)>0 and len(by_step)==len(done) and all(r['step'] in by_step for r in done)
        receipt_ok=receipt_ok and all(r['ego_packets']==1 and r['actual_rsu_packets']==r['delivered_packets'] and r['actual_rsu_packets']==(0 if r['drop_active'] else 1) for r in completed_receipts)
        window=case['recovery_schedule'].get('drop_window_s')
        schedule_ok=all(r['drop_active']==(window is not None and window[0]<=r['elapsed']<window[1]) for r in completed_receipts)
        expected_models={h for _,h in read(HERE/'SOURCE_MODEL_REFERENCE.json')['models']}
        runtime_checks.update(shared_input_receipts=receipt_ok,input_schedule=schedule_ok,model_hashes={r.get('sha256') for r in models}==expected_models)
        save(out/'runtime_checks.json',dict(checks=runtime_checks,failed=[k for k,v in runtime_checks.items() if not v],mode_audit=mode_audit,subprocess_returncode=proc.returncode))
        valid=all(runtime_checks.values())
        from formal_metrics import evaluate as formal_evaluate
        endpoint=formal_evaluate(official,end,outcome,graceful,scene,valid)
        save(out/'formal_endpoint.json',endpoint)
        if endpoint['errors']:raise RuntimeError('Recovery endpoint incomplete: '+str(endpoint['errors']))
        evaluation=evaluate(case,scene,receipts,outcome,end.get('collision_events',[]))
        road_rows=rr('road_occupancy')
        evaluation['raw_road_query_anomaly_frames']=[r['frame'] for r in road_rows if not r['all_sampled_points_driving']]
        evaluation['road_records']=len(road_rows)
        evaluation['road_legal_pass']=False
        from recovery_endpoints import evaluate as prescribed_recovery
        prescribed=prescribed_recovery(case,scene,road_rows,endpoint,evaluation)
        save(out/'recovery_prescribed_completion.json',prescribed)
        save(out/'recovery_evaluation.json',evaluation)
        result=dict(candidate_id=case['candidate_id'],method=a.method,condition=a.condition,outcome=outcome,evidence_complete=valid,returncode=proc.returncode,inference_completed=len(done),method_controls_unchanged=control_ok,mode_audit=mode_audit,common_input_receipts_verified=receipt_ok,input_schedule_verified=schedule_ok,input_loss_exposed=evaluation.get('input_loss_exposed',False),model_loads=models,scene_end=end,cleanup_verified=True,navigation_verified=nav_ok,recovery_revision_verified=revision_ok,unexpected_errors=unexpected,method_revision='REC_CAND_V5' if a.method=='M2' else 'UNCHANGED',evaluation={k:v for k,v in evaluation.items() if k!='records'},formal_runs=0,G0_G1='NOT_APPROVED')
    except Exception as exc:error=repr(exc);(out/'cell_failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        identity=check(root)
        if identity['mismatches']:error=error or 'Original source changed'
        complete=error is None and result.get('evidence_complete',False)
        save(out/'smoke_summary.json',dict(status='METHOD_EVIDENCE_COMPLETE' if complete else 'METHOD_EVIDENCE_INCOMPLETE',results=[result] if result else [],error=error,final_source_identity=identity,G0_G1='NOT_APPROVED',formal_runs=0,execution_variant='NAV_PP_V1',scope='Recovery18 C0 engineering; common RSU-loss interface, offline independent geometry; shared navigation variant; no formal or legal approval'))
    if not complete:raise SystemExit(2)
if __name__=='__main__':main()
