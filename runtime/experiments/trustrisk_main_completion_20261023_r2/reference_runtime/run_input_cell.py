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
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--site',required=True);p.add_argument('--method',choices=['B_PHY'],required=True);p.add_argument('--condition',choices=['C0','C1'],required=True);p.add_argument('--port',type=int,default=41000);p.add_argument('--m1-id',choices=['T0','T1','T2','T3','T4','T5'],default='T0');a=p.parse_args()
    root=Path(a.root).resolve();out=Path(a.out).resolve();label=a.method+'_'+a.condition
    subprocess.check_call([sys.executable,str(HERE/'verify_package.py')]);subprocess.check_call([sys.executable,str(HERE/'prepare.py'),'--root',str(root),'--out',str(out),'--site',a.site,'--m1-id',a.m1_id])
    result={};error=None
    try:
        import carla
        c=carla.Client('127.0.0.1',a.port);c.set_timeout(30.)
        def inventory():return [dict(id=x.id,type=x.type_id) for x in c.get_world().get_actors() if x.type_id.startswith(('vehicle.','walker.','sensor.'))]
        if inventory():raise RuntimeError('Nonempty world before cell')
        case=read(out/'site.json')
        if hashlib.sha256(c.get_world().get_map().to_opendrive().encode()).hexdigest()!=case['opendrive_sha256']:raise RuntimeError('Map identity mismatch')
        expected=read(HERE/'CASE_MANIFEST.json').get(case['candidate_id'])
        if not expected or hashlib.sha256((out/'site.json').read_bytes()).hexdigest()!=expected:raise RuntimeError('Candidate differs from pinned physical/input case')
        screen=surface_preflight(c.get_world(),carla,case);save(out/'alignment_surface_preflight.json',screen)
        if screen.get('applicable') and not screen.get('accepted'):raise RuntimeError('Revised RTV corridor screen failed; no method run started')
        route_screen=route_preflight(root,c.get_world(),carla,case);save(out/'native_route_preflight.json',route_screen)
        if not route_screen['accepted']:raise RuntimeError('Native interpolated route leaves intended corridor or backtracks; actors not started')
        save(out/'navigation_route.json',dict(accepted=route_screen['accepted'],gps_scope=route_screen['gps_scope'],gps_route=route_screen['gps_route']))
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
        timing=rr('timing');done=[r for r in timing if r['state']=='INFERENCE_COMPLETED'];delivered=[r for r in timing if r['state']=='DELIVERED'];controls=rr('applied_control');scene=rr('scene');native=rr('native_visibility');perception=rr('perception');models=rr('model_loads');speeds=rr('speed_audit')
        mode_audit=audit_mode(log,a.method)
        if a.method in ('M2','O_CV'):mode_audit['source_semantics']='REC_CAND_V5 development recovery adapter on '+a.method+'; not unchanged historical full'
        timing_ok=bool(delivered) and all(abs(r['configured_delay']-delay)<1e-8 and r['queue_age']>=delay-1e-5 and r['sensors'] and all(m['aoi_s']>=r['queue_age']-1e-5 for m in r['sensors']) for r in delivered)
        method_controls=[r for r in controls if r['provider']=='METHOD']
        control_ok=len(method_controls)==len(done)>0 and all(r.get('audit_driver_override') and r.get('driver')=='LIVE_FUSED_CONFIRMATION_REFERENCE_V1' and (not r.get('target_input_used') or bool((r.get('gate') or {}).get('open'))) for r in controls)
        native_ok=len(native)==2*len(done) and {r['source'] for r in native}=={'ego','rsu'}
        perception_ok=(len(perception)==len(done) and not any(r.get('nonfinite_paths') for r in perception)) if a.method in ('M1','M2','B_PHY') else len(perception)==0
        m1=rr('m1');expected_m1=read(out/'M1_CONFIG.json');config_ok=all(r['config']==expected_m1 for r in m1)
        if a.method=='M1' and not config_ok:raise RuntimeError('Executed M1 config differs from staged candidate')
        m1_ok=len(m1)==len(done) if a.method=='M1' else len(m1)==0
        official=[]
        for i,f in enumerate(sorted(resultroot.rglob('results.json'))):
            save(out/('evaluator_diagnostic_'+str(i)+'.json'),read(f));official.extend(read(f).get('_checkpoint',{}).get('records',[]))
        graceful=read(out/'native_terminal_receipt.json')
        controlled=bool(reason) and not graceful and ('TRUSTRISK_PILOT_TERMINAL:'+reason) in log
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
        valid=model_ok and revision_ok and nav_ok and control_ok and mode_audit['mode_verified'] and timing_ok and native_ok and perception_ok and m1_ok and bool(models) and bool(end) and locks_ok and not unexpected and (controlled or bool(graceful) or route_complete or evaluator_blocked or evaluator_timed_out) and 'Valid results, skip!' not in log and (controlled or proc.returncode==0)
        if reason and reason.startswith('INVALID_'):valid=False
        from initial_state_review import audit as initial_state_audit
        initial_state=initial_state_audit(case,scene,read(out/(label+'_initial_velocity_setup.json')))
        from approach_review import audit as approach_audit
        moving_approach=approach_audit(case,scene);save(out/'moving_approach_audit.json',moving_approach)
        save(out/'initial_state_audit.json',initial_state);valid=valid and initial_state['verified'] and moving_approach['verified']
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
        input_report=audit(case,scene,native,timing,perception,delay,perception_required=a.method in ('M1','M2','B_PHY'));save(out/'input_gate.json',input_report)
        if input_report['errors']:raise RuntimeError('Native input timing/coverage audit failed')
        exposure=mechanism(case,scene,dict(terminal,reason=outcome));save(out/'mechanism_summary.json',exposure)
        result=dict(input_gate=input_report,candidate_id=case['candidate_id'],evaluator_blocked=evaluator_blocked,blocked_is_automatic_safe_hold=False,execution_variant='LIVE_FUSED_CONFIRMATION_REFERENCE_V1',navigation_verified=nav_ok,navigation_records=len(navigation),method=a.method,condition=a.condition,family=case['family'],outcome=outcome,evidence_complete=valid,controlled_terminal=controlled,unexpected_errors=unexpected,returncode=proc.returncode,inference_completed=len(done),mode_audit=mode_audit,audit_driver_verified=control_ok,method_controls_unchanged=False,timing_verified=timing_ok,native_records=len(native),perception_records=len(perception),m1_records=len(m1),speed_audit_records=len(speeds),trigger_observed=trigger is not None,speed_at_trigger_mps=trigger['ego']['speed'] if trigger else None,calibration_speed_mps=case['ego_speed_mps'],target_path_completed=any(r['target_path_completed'] for r in scene),model_loads=models,scene_end=end,cleanup_verified=True,actual_target_detection_coverage='NOT_ESTABLISHED',official_scores_usable=False)
        occupancy=road_summary(rows(out/(label+'_road_occupancy.jsonl')),exposure,end.get('collision_events',[]));save(out/'joint_road_interaction_summary.json',occupancy)
        closeout=closeout_review(case,scene,rows(out/(label+'_road_occupancy.jsonl')),outcome);save(out/'closeout.json',closeout)
        from opportunity_audit import audit_folder
        result['opportunity']=audit_folder(out,label,case)
        if result['opportunity']['errors']:raise RuntimeError('Input opportunity audit integrity failure')
        from reference_review import review_folder
        result['information_reference']=review_folder(out,label,case,outcome)
        if result['information_reference']['errors']:raise RuntimeError('Reference authority/evidence audit failed: '+str(result['information_reference']['errors']))
        result['method_revision']='LIVE_FUSED_CONFIRMATION_REFERENCE_V1'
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
        save(out/'smoke_summary.json',dict(status='INFORMATION_REFERENCE_COMPLETE' if complete else 'INFORMATION_REFERENCE_INCOMPLETE',results=[result] if result else [],error=error,final_source_identity=identity,G0_G1='NOT_APPROVED',formal_runs=0,execution_variant='LIVE_FUSED_CONFIRMATION_REFERENCE_V1',scope='Live model-confirmed privileged reference; no GT anticipatory control before confirmation; not M0/M1/M2 or a formal score; legal qualification pending'))
    if not complete:raise SystemExit(2)
if __name__=='__main__':main()
