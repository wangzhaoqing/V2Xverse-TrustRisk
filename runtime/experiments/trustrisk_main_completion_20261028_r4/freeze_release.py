"""One consolidated evidence-based freeze; no threshold/label fitting to quotas."""
import collections,json,shutil
from pathlib import Path
from suite_io import read,write,sha,files
from risk_rules import classify
HERE=Path(__file__).resolve().parent
FAMILIES=['GHO','ULT','IVI','CUT','RTV']

def manifest(folder):
    hashes=files(folder);hashes.pop('MANIFEST.sha256.json',None)
    write(folder/'MANIFEST.sha256.json',hashes)

def build(out,state,recovery,heldout):
    if state.get('parent_verified')!=read(HERE/'PARENT_BINDING.json')['state_sha256']:
        raise ValueError('Accepted parent receipt has not been verified')
    dest=out/'freeze';dest.mkdir(exist_ok=True);e=dest/'evidence';e.mkdir(exist_ok=True)
    runtime=dest/'runtime'
    if not runtime.exists():shutil.copytree(HERE/'methods',runtime,ignore=shutil.ignore_patterns('__pycache__','cases'))
    shutil.copyfile(HERE/'Town05_geometry.xodr',dest/'Town05_geometry.xodr')
    cases=dest/'cases';cases.mkdir(exist_ok=True)
    write(e/'parent_binding.json',read(HERE/'PARENT_BINDING.json'))
    for name in ['SEALED_REPLACEMENT_REUSE.json','HELDOUT_REFERENCE_TAIL_REUSE.json','HELDOUT_REFERENCE_TAIL.json','UPSTREAM_ROUTE_REUSE.json','REFERENCE_ENDPOINT_ANCHOR.json','SLOT_BINDING_CORRECTION.json']:
        if (out/name).exists():shutil.copyfile(out/name,e/name)
    write(e/'closeout_receipt.json',dict(native_terminal_gate=True,
        recovery_physical_passed=sum(r['physical_substrate_accepted'] for r in recovery['records']),
        original_terminal_runs_reused=2,parent_manifest=read(HERE/'PARENT_BINDING.json')['evidence_manifest_sha256']))
    main=[];gaps=[];risk=[];rules=read(HERE/'REUSED_RISK_AND_CORRIDOR.json')['priority_rules']
    parent=read(HERE/'INSTANCE_REUSE_50.json')['records']
    for original in parent:
        old=original['candidate_id'];newheld=old=='GHO_Q11'
        replacement=state.get('main_replacements',{}).get(old)
        if replacement:
            case=read(out/replacement['case_file']);cid=case['candidate_id'];family=case['family'];proof=replacement['proof']
            bank=next((b for b in read(out/'CANDIDATE_BANK.json' if (out/'CANDIDATE_BANK.json').exists() else HERE/'CANDIDATE_BANK.json') if b['candidate_id']==cid and b['slot']==old),None)
            if not bank or sha(out/replacement['case_file'])!=bank['sha256'] or case.get('prospective_replaces')!=old:raise ValueError('Prospective replacement identity mismatch')
            coast=proof.get('coast_physics',[]);baseline=proof.get('current_C0_baselines',[]);delayed=proof.get('current_C0_delayed',[])
            physical=replacement['physical_qualified'] and len(coast)==3 and all(r.get('execution_complete') and r.get('target_contact_callbacks') for r in coast)
            base=len(baseline)==3 and all(r.get('execution_complete') and r.get('information_reference',{}).get('physical_reference_succeeded') for r in baseline)
            physical=physical and len(delayed)==3 and all(r.get('execution_complete') and r.get('risk_outcome')=='TARGET_CONTACT_WITH_DELAYED_REFERENCE' for r in delayed)
            conditions=replacement['condition_feasibility']
            if conditions['C0']!=base:raise ValueError('Replacement C0 reference feasibility does not match evidence')
        elif newheld:
            if not heldout or not heldout.get('qualified_case'):
                gaps.append(dict(group='MAIN_GHO',candidate_id='GHO_HOLDOUT_01',reason='HELDOUT_PHYSICAL_AND_LIVE_INPUT_REQUIRED'));continue
            case=read(out/heldout['qualified_case']);cid=case['candidate_id'];family='GHO'
            proof=dict(history=read(out/'heldout_history.json'),physical=read(out/'heldout_physical/summary.json'),live=heldout['live'])
            physical=proof['history']['eligible_for_reserved_probe'] and proof['physical']['physical_repeat_qualified_count']==1
            physical=physical and all(v.get('prefix_verified') for v in heldout['live'].values())
            conditions={k:bool(v.get('reference_clean')) for k,v in heldout['live'].items()}
            base=conditions.get('C0',False)
        else:
            cid=old;family=original['family'];case=read(HERE/'methods'/original['case_file'])
            proof=dict(original=original,information=[read(HERE/x['file']) for x in original['inputs']],references=[read(HERE/x['file']) for x in original['references']])
            physical=bool(original['original_physical_evidence']['three_pair_consistent']) if original.get('original_physical_evidence') else bool(original['engineering_evidence_reusable'])
            conditions={c:any(x['condition']==c and read(HERE/x['file']).get('physical_reference_succeeded') for x in original['references']) for c in ['C0','C1']}
            base=conditions['C0']
        path=cases/(cid+'.json')
        if replacement:shutil.copyfile(out/replacement['case_file'],path)
        elif newheld:write(path,case)
        else:shutil.copyfile(HERE/'methods'/original['case_file'],path)
        negative=not replacement and not newheld and original['physical_class']=='NONCONTACT_CONTROL'
        if negative:
            clearance=(original.get('original_physical_evidence') or {}).get('first_coast_geometry',{}).get('minimum_sampled_planar_body_clearance_m')
            label=dict(label='LOW',reason='REPEATED_NONCONTACT_CONTROL_WITH_POSITIVE_SAMPLED_CLEARANCE') if physical and clearance is not None and clearance>0 else dict(label=None,reason='LOW_CONTROL_CLEARANCE_UNRESOLVED')
        else:
            probes=[v['report'] for k,v in state['records'].items() if k.startswith('risk_'+cid+'_r')]
            label=classify(base,probes);proof['response_delay_probes']=probes
        proof.update(case_sha256=sha(path),family=family,declared_corridor=rules[family],risk=label,
            condition_reference_feasibility=conditions,method_scores_used=False,global_legal_certificate=False)
        pf='evidence/main_'+cid+'.json';write(dest/pf,proof)
        entry=dict(candidate_id=cid,family=family,case_file='cases/'+cid+'.json',case_sha256=sha(path),
            physical_accepted=physical,corridor_accepted=physical,declared_priority_rule=rules[family],
            risk_label=label['label'],independent_action_margin_basis=label['reason'] if label['label'] else None,
            held_out_layout=newheld,holdout_history_evidence=pf if newheld else None,
            condition_reference_feasibility=conditions,evidence=[pf,'evidence/parent_binding.json'])
        main.append(entry);risk.append(dict(candidate_id=cid,family=family,**label))
        if not physical:gaps.append(dict(group='MAIN_PHYSICAL',candidate_id=cid,reason='PHYSICAL_OR_CORRIDOR_EVIDENCE_UNRESOLVED'))
        route=out/'published_routes'/(cid+'.json')
        if not route.exists() or read(route).get('case_sha256')!=sha(path):gaps.append(dict(group='MAIN_ROUTE',candidate_id=cid,reason='PUBLIC_ROUTE_BATCH_NOT_ACCEPTED'))
        if not label['label']:gaps.append(dict(group='MAIN_RISK',candidate_id=cid,reason=label['reason']))
    counts={f:dict(collections.Counter(x['risk_label'] for x in main if x['family']==f)) for f in FAMILIES}
    for f in FAMILIES:
        if counts[f]!=dict(LOW=3,BOUNDARY=4,HIGH=3):gaps.append(dict(group='MAIN_ALLOCATION',family=f,observed=counts[f],required=dict(LOW=3,BOUNDARY=4,HIGH=3)))
    rec=[]
    revisions={r['candidate_id']:r for r in read(HERE/'RELEASE_PROTOCOL.json')['new_cyclist_recovery']}
    for r in recovery['records']:
        cid=r['candidate_id'];source=HERE/'methods/cases'/(cid+'.json');c=read(source)
        rp=out/'published_routes'/(cid+'.json')
        route=read(rp) if rp.exists() else {}
        accepted=r['physical_substrate_accepted'] and route.get('accepted') is True and route.get('case_sha256')==sha(source)
        if cid in revisions:
            probes=r.get('new_physical_probes',[])
            accepted=accepted and len(probes)==3 and all(p['physical_reference_passed'] and p['candidate_id']==cid for p in probes) and r.get('current_case_sha256')==sha(source)
        shutil.copyfile(source,cases/(cid+'.json'))
        proof='evidence/recovery_'+cid+'.json';write(dest/proof,r)
        rec.append(dict(candidate_id=cid,state=c['recovery_case'],case_file='cases/'+cid+'.json',case_sha256=sha(source),
            target_semantic=c.get('target_semantic','PEDESTRIAN' if c['target_blueprint'].startswith('walker.') else 'MOTOR_VEHICLE'),
            physical_accepted=accepted,corridor_accepted=accepted,
            evidence=[proof,'evidence/parent_binding.json']))
        if not accepted:gaps.append(dict(group='RECOVERY_PHYSICAL',candidate_id=cid,reason='REVISED_PHYSICAL_REFERENCE_NOT_QUALIFIED'))
    coverage=collections.Counter(r['target_semantic'] for r in rec)
    if not coverage.get('CYCLIST') or not coverage.get('PEDESTRIAN'):gaps.append(dict(group='RECOVERY_COVERAGE',reason='BOTH_PEDESTRIAN_AND_CYCLIST_REQUIRED'))
    write(e/'MAIN_INSTANCES.json',dict(records=main));write(e/'RECOVERY_INSTANCES.json',dict(records=rec))
    case_hash={x['candidate_id']:x['case_sha256'] for x in main+rec};write(runtime/'CASE_MANIFEST.json',case_hash)
    if (out/'published_routes').exists():(runtime/'PUBLISHED_ROUTES').mkdir(exist_ok=True)
    for route in (out/'published_routes').glob('*.json'):shutil.copyfile(route,runtime/'PUBLISHED_ROUTES'/route.name)
    manifest(runtime)
    jobs=[]
    # Balance method order per physical instance while retaining all condition pairs.
    for i,r in enumerate(main):
        methods=['M0','M1','M2','O_CV'];methods=methods[i%4:]+methods[:i%4]
        for c in ['C0','C1']:
            for m in methods:jobs.append(dict(job_id=r['candidate_id']+'_'+m+'_'+c,candidate_id=r['candidate_id'],family=r['family'],method=m,condition=c,case_file=r['case_file'],case_sha256=r['case_sha256'],risk_label=r['risk_label'],held_out_layout=r['held_out_layout'],condition_reference_feasible=r['condition_reference_feasibility'].get(c)))
    write(dest/'RUN_MATRIX_400.json',dict(jobs=jobs,expected=400))
    jobs=[]
    for i,r in enumerate(rec):
        methods=['M0','M1','M2'];methods=methods[i%3:]+methods[:i%3]
        for m in methods:jobs.append(dict(job_id=r['candidate_id']+'_'+m+'_C0',candidate_id=r['candidate_id'],state=r['state'],method=m,condition='C0',case_file=r['case_file'],case_sha256=r['case_sha256']))
    write(dest/'RUN_MATRIX_90.json',dict(jobs=jobs,expected=90))
    write(dest/'FROZEN_PROTOCOL.json',dict(version='V2_INTEGRATED_FREEZE_V1',package_manifest_sha256=sha(HERE/'MANIFEST.sha256.json'),
        method_lock=read(HERE/'METHOD_LOCK.json'),source_model_identity=read(HERE/'PARENT_BINDING.json')['source_model_identity'],
        metric_protocol=read(HERE/'METRIC_PROTOCOL.json'),risk_protocol=read(HERE/'RELEASE_PROTOCOL.json'),
        main_completion_protocol=read(HERE/'MAIN_COMPLETION_PROTOCOL.json'),recovery90_is_preceding_actor_revision=True,
        constructed_candidate_bank_sha256=sha(out/'CANDIDATE_BANK.json') if (out/'CANDIDATE_BANK.json').exists() else None,
        corridor_rules=rules,statistics=read(HERE/'STATISTICS_DRAFT.json'),
        heldout_slot_replacement='GHO_Q11 -> GHO_HOLDOUT_01 fixed before new outcomes',
        developmental_results_count_as_formal=False,algorithm_failures_retained=True))
    main_ready=len(main)==50 and not any(g['group'].startswith('MAIN') for g in gaps)
    recovery_ready=len(rec)==30 and all(r['physical_accepted'] and r['corridor_accepted'] for r in rec) and bool(coverage.get('CYCLIST'))
    seals=files(dest)
    # Qualifications are outputs, not inputs to their own evidence seal.
    seals={k:v for k,v in seals.items() if k not in ['MAIN_QUALIFICATION.json','RECOVERY_QUALIFICATION.json','FREEZE_REPORT.json']}
    for scope,ready in [('main',main_ready),('recovery',recovery_ready)]:
        q=dict(version='V2_QUALIFICATION_V2',scope=scope,ready=ready,package_manifest_sha256=sha(HERE/'MANIFEST.sha256.json'),
            evidence_files=seals,runtime_manifest_sha256=sha(runtime/'MANIFEST.sha256.json'),
            instance_qualification='evidence/'+('MAIN_INSTANCES.json' if scope=='main' else 'RECOVERY_INSTANCES.json'),
            closeout_receipt='evidence/closeout_receipt.json',matrix_file='RUN_MATRIX_400.json' if scope=='main' else 'RUN_MATRIX_90.json')
        write(dest/(scope.upper()+'_QUALIFICATION.json'),q)
    result=dict(main_ready=main_ready,recovery_ready=recovery_ready,risk_counts=counts,
        recovery_semantic_coverage=dict(coverage),main_instances=len(main),recovery_instances=len(rec),
        consolidated_gaps=gaps,forced_risk_assignment=False,automatic_reconstruction=False,
        formal_main_budget=400,formal_recovery_budget=90)
    write(dest/'FREEZE_REPORT.json',result)
    return result
