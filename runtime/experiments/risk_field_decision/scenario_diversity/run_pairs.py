"""Resume the fixed all-type native paired campaign with per-trial evidence."""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

from stage_pair import stage,HERE,ROOT

OUT=ROOT/'results/scenario_diversity_20261128/paired'
METHODS=('M2','P26')


def save(path,value):
    draft=path.with_suffix('.tmp')
    draft.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    draft.replace(path)
    if path==OUT/'state.json':
        parent=OUT.parent/'state.json'
        parent.write_text(json.dumps(dict(value,campaign='ALL_TYPES_PAIRED',
            report_path=str(OUT/'report.json')),ensure_ascii=False,indent=2)+'\n')


def jobs():
    original=json.loads((HERE/'prepared_manifest.json').read_text())
    preferred={'CutIn':'Scenario2'}
    chosen={}
    for row in original:
        cfg=next(HERE/name for name in row['files'] if name.endswith('/scenario.yaml'))
        kind=cfg.parent.name.split('_',1)[1]
        if kind in ('ControlLoss','FreeRide'):
            continue
        if kind not in chosen or row['family']==preferred.get(kind):
            chosen[kind]=dict(row,cfg=str(cfg),kind=kind,case=cfg.parent.name)
    result=sorted(chosen.values(),key=lambda r:(r['kind'] in
        ('OppositeVehicleRunningRedLight','SignalizedJunctionLeftTurn','SignalizedJunctionRightTurn','NoSignalJunctionCrossing'),r['kind']))
    assert len(result)==21, 'Expected all 21 registered interaction types'
    return result


def measure(folder):
    records=[record for path in (folder/'native_results').rglob('results.json')
        for record in json.loads(path.read_text()).get('_checkpoint',{}).get('records',[])]
    telemetry=folder/'decision_hud.jsonl'
    levels={}; stopped=0; count=0; ids={}; closest=None
    actors=json.loads((folder/'scenario_instantiation.json').read_text()) if (folder/'scenario_instantiation.json').exists() else []
    target_ids={actor['id'] for group in actors for scenario in group for actor in scenario['actors']}
    if telemetry.exists():
        with telemetry.open() as stream:
            for line in stream:
                row=json.loads(line); count+=1
                key=str(row['level']);levels[key]=levels.get(key,0)+1
                stopped+=int(row['speed_mps']<.1)
                state=row.get('scene')
                if not state:continue
                for actor,xy,_ in state[6]:
                    if actor not in target_ids:continue
                    ids.setdefault(actor,[]).append(xy)
                    d=((xy[0]-state[3])**2+(xy[1]-state[4])**2)**.5
                    closest=d if closest is None else min(closest,d)
    movement={str(actor):sum(((b[0]-a[0])**2+(b[1]-a[1])**2)**.5
        for a,b in zip(points,points[1:])) for actor,points in ids.items()}
    native=records[0] if records else None
    collisions=None
    if native is not None:
        collisions=sum(len(items) for key,items in native.get('infractions',{}).items() if key.startswith('collisions_'))
    closure_path=folder/'interaction_closure.json'
    closure=json.loads(closure_path.read_text()) if closure_path.exists() else None
    return dict(native_records=records,scenario_instantiation=actors,
        interaction_closure=closure,
        safe_complete_interaction=bool(native and native['status']=='Completed' and collisions==0 and closure and closure['ready_to_finish']),
        zero_collision=None if collisions is None else collisions==0,
        collision_count=collisions,native_status=native['status'] if native else 'NO_NATIVE_TERMINAL',
        route_pct=native.get('scores',{}).get('score_route') if native else None,
        full_passage=bool(native and native['status']=='Completed' and native['scores']['score_route']>=99.9 and collisions==0),
        stopped_seconds=stopped*.05,observed_seconds=count*.05,levels=levels,
        scenario_actor_count=len(target_ids),observed_scenario_actor_count=len(ids),
        actor_travel_m=movement,minimum_actor_center_distance_m=closest,
        interaction_note='Actor generation, travel and center distance are activation evidence; not a collision clearance certificate')


def report(plan):
    results=[]
    for row in plan:
        for method in METHODS:
            path=OUT/row['case']/method/'attempt_1/result.json'
            if path.exists():results.append(json.loads(path.read_text()))
    totals={}
    for method in METHODS:
        items=[r for r in results if r['method']==method]
        totals[method]=dict(measured=len(items),planned=len(plan),safe_full_passage=sum(r.get('full_passage',False) for r in items),
            safe_complete_interaction=sum(r.get('safe_complete_interaction',False) for r in items),
            zero_collision=sum(r.get('zero_collision') is True for r in items),
            no_native_terminal=sum(r.get('native_status')=='NO_NATIVE_TERMINAL' for r in items),
            stopped_seconds=sum(r.get('stopped_seconds',0.) for r in items))
    save(OUT/'report.json',dict(planned_interaction_types=len(plan),planned_trials=len(METHODS)*len(plan),
        measured_trials=len(results),totals=totals,results=results))
    return len(results)


def reset_project_server(port):
    """Recycle this campaign's own server after each native trial, never others."""
    units={31200:'v2xverse-diversity-carla-20261128',41000:'v2xverse-paired-carla-20261126'}
    if port not in units:raise RuntimeError('Server reset is restricted to dedicated project units')
    unit=units[port]
    subprocess.check_call(['systemctl','--user','restart','--no-block',unit])
    start=time.time();killed=False
    import carla
    while time.time()-start<80:
        state=subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','--value']).decode().strip()
        if state=='deactivating' and time.time()-start>5 and not killed:
            subprocess.check_call(['systemctl','--user','kill','--signal=SIGKILL',unit]);killed=True
        if state=='active':
            try:
                client=carla.Client('127.0.0.1',port);client.set_timeout(2.)
                version=client.get_server_version();client.get_world().get_snapshot()
                return dict(port=port,server_version=version,client_version=client.get_client_version(),
                    restarted_at=time.time(),unit=unit)
            except RuntimeError:pass
        time.sleep(1)
    raise RuntimeError('Project31200 failed bounded restart/read-only RPC readiness')


def main():
    global OUT,METHODS
    parser=argparse.ArgumentParser()
    parser.add_argument('--cell', nargs=2, metavar=('CASE','METHOD'))
    parser.add_argument('--port',type=int,default=31200)
    parser.add_argument('--campaign-dir',type=Path,default=OUT)
    parser.add_argument('--complete-interaction',action='store_true')
    parser.add_argument('--smooth-l0',action='store_true')
    parser.add_argument('--level-persistence',action='store_true')
    parser.add_argument('--level-policy',type=Path)
    parser.add_argument('--research-policy', type=Path)
    parser.add_argument('--cache-contact-geometry', action='store_true')
    parser.add_argument('--methods',nargs='+',choices=('M2','P26'),default=['M2','P26'])
    args=parser.parse_args()
    METHODS=tuple(dict.fromkeys(args.methods))
    OUT=args.campaign_dir.resolve()
    OUT.mkdir(exist_ok=True)
    planpath=OUT/'plan.json'
    if not planpath.exists():save(planpath,jobs())
    plan=json.loads(planpath.read_text())
    if args.cell and (args.cell[0] not in {j['case'] for j in plan} or args.cell[1] not in METHODS):
        parser.error('Unknown case or method')
    for job in plan:
        for method in METHODS:
            if args.cell and [job['case'], method] != args.cell:
                continue
            folder=OUT/job['case']/method/'attempt_1'
            if (folder/'result.json').exists():continue
            if folder.exists() and any(folder.iterdir()):
                archive=folder.with_name('attempt_1_interrupted_'+str(int(time.time())))
                folder.rename(archive)
                save(archive/'resume_archive.json',dict(reason='Unfinished infrastructure attempt preserved before fresh staging',
                    original_path=str(folder),archive_path=str(archive)))
            while True:
                available=next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
                required=10 if method=='P26' else 8
                if available>=required*1024*1024:break
                save(OUT/'state.json',dict(stage='WAITING_FOR_MEMORY',case=job['case'],method=method,available_kib=available))
                time.sleep(15)
            folder.mkdir(parents=True,exist_ok=True)
            cfg=Path(job['cfg']); start=time.time()
            save(OUT/'state.json',dict(stage='STAGING',case=job['case'],method=method,port=args.port,folder=str(folder),planned_trials=len(plan)*len(METHODS),measured_trials=report(plan)))
            try:
                save(folder/'server_lifecycle.json',reset_project_server(args.port))
                agent=stage(folder,cfg,method)
                contact_cached = args.cache_contact_geometry and method == 'P26'
                if contact_cached:
                    # Install exclusively in this staged copy, before planner imports.
                    shutil.copyfile(str(HERE/'contact_cache.py'),str(folder/'l2_field/contact_cache.py'))
                    with (folder/'l2_field/contact.py').open('a') as contact_module:
                        contact_module.write("\nimport sys\nfrom .contact_cache import install as _install_geometry_cache\n_install_geometry_cache(sys.modules[__name__])\n")

                if args.level_policy:
                    if not args.level_persistence:
                        raise ValueError('--level-policy requires --level-persistence')
                    shutil.copyfile(str(args.level_policy),str(folder/'level_persistence.py'))
                if args.research_policy:
                    policy = args.research_policy.resolve()
                    if method != 'P26' or policy != OUT/'policy' or not args.level_persistence:
                        raise ValueError('Candidate requires its frozen policy folder and enabled P26 state machine')
                    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in policy.glob('*.py')}
                    if hashes != json.loads((policy/'hashes.json').read_text()):
                        raise ValueError('Frozen research policy hash mismatch')
                    spec = importlib.util.spec_from_file_location('stage_candidate',str(policy/'stage_candidate.py'))
                    candidate = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(candidate)
                    candidate.stage(folder)
                    save(folder/'candidate_identity.json',dict(candidate=OUT.name,policy_hashes=hashes,
                        staged_sha256={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in folder.rglob('*.py')}))
                script=(ROOT/'scripts/eval_driving_e2e.sh').read_text()
                replacements={'export ROUTES=':str(cfg.parent/'route.xml'),
                    'export SCENARIOS=':str(cfg.parent/'scenarios.json'),
                    'export SCENARIOS_PARAMETER=':str(cfg),'export RESULT_ROOT=':str(folder/'native_results'),
                    'export TEAM_AGENT=':str(agent),'export TEAM_CONFIG=':str(folder/'agent.yaml')}
                for prefix,value in replacements.items():
                    assert sum(line.startswith(prefix) for line in script.splitlines())==1
                    script='\n'.join(prefix+value if line.startswith(prefix) else line for line in script.splitlines())+'\n'
                script=script.replace('python '+'$'+'{LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_parameter.py',sys.executable+' -u '+str(HERE/'native_entry.py'))
                (folder/'evaluate.sh').write_text(script)
                (folder/'carla_recording').mkdir(exist_ok=True)
                env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_','MONTH3_'))}
                env.update(PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'],
                    PYTHONPATH=str(folder)+os.pathsep+str(HERE)+os.pathsep+str(HERE.parent),
                    FAST_EVAL='1',CUDA_VISIBLE_DEVICES='0',CUDA_LAUNCH_BLOCKING='0',
                    CUDA_MODULE_LOADING='LAZY',
                    LD_PRELOAD=str(ROOT/'vendor/cuda_lazy_runtime/11.8.89/nvidia/cuda_runtime/lib/libcudart.so.11.0'),
                    OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                    TRUSTRISK_ENABLED='1',TRUSTRISK_MODE='perception',TRUSTRISK_METHOD_LABEL='M2',
                    TRUSTRISK_RECOVERY_CANDIDATE='1',TRUSTRISK_RSU_DELAY_S='0',
                    TRUSTRISK_NAV_ROUTE=str(folder/'navigation_route.json'),
                    TRUSTRISK_RSU_TRACE=str(folder/'M2_C0_timing.jsonl'),
                    TRUSTRISK_FIELD_PLANNER='1' if method=='P26' else '0',
                    TRUSTRISK_ADAPTIVE_BYPASS='1' if method=='P26' else '0',
                    DIVERSITY_METHOD=method,DIVERSITY_TRIAL=str(folder),RECORD_PATH=str(folder/'carla_recording'))
                env['DIVERSITY_COMPLETE_INTERACTION']='1' if args.complete_interaction else '0'
                env['DIVERSITY_LEAD_STOP_GATE'] = '1' if job.get('lead_stop_gate') else '0'
                env['DIVERSITY_CUTIN_LANE_CONTROL'] = '1' if job.get('cutin_lane_control') else '0'
                env['DIVERSITY_SMOOTH_L0']='1' if args.smooth_l0 else '0'
                env['DIVERSITY_LEVEL_PERSISTENCE']='1' if args.level_persistence else '0'
                save(folder/'runtime_options.json',dict(complete_interaction=args.complete_interaction,
                    lead_stop_gate=bool(job.get('lead_stop_gate')),
                    lead_stop_adapter_sha256=hashlib.sha256((HERE/'follow_fixture.py').read_bytes()).hexdigest(),
                    contact_geometry_cache=contact_cached,
                    staged_contact_sha256=hashlib.sha256((folder/'l2_field/contact.py').read_bytes()).hexdigest(),
                    contact_cache_sha256=hashlib.sha256((HERE/'contact_cache.py').read_bytes()).hexdigest() if contact_cached else None,
                    cutin_lane_control=bool(job.get('cutin_lane_control')),cutin_adapter_sha256=hashlib.sha256((HERE/'cutin_fixture.py').read_bytes()).hexdigest(),
                    smooth_l0=args.smooth_l0,level_persistence=args.level_persistence,
                    level_policy_sha256=hashlib.sha256((folder/'level_persistence.py').read_bytes()).hexdigest(),
                    cuda_runtime='process-local 11.8.89 lazy loading; Torch/model unchanged',scenario_adapter_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                        for name in ('native_entry.py','route_trigger_fix.py','occluder_layout.py','interaction_observer.py','nominal_servo.py','level_persistence.py')}))
                save(OUT/'state.json',dict(stage='RUNNING',case=job['case'],method=method,port=args.port,folder=str(folder),planned_trials=len(plan)*len(METHODS),measured_trials=report(plan),started_at=start))
                with (folder/'evaluator.log').open('w') as log:
                    code=subprocess.call(['bash',str(ROOT/'scripts/with_legacy_paths.sh'),'bash',str(folder/'evaluate.sh'),
                        job['route_id'],str(args.port),'all_types_'+method+'_'+job['case'],'0','codriving_local_8_10',''],cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT)
                result=dict(measure(folder),case=job['case'],kind=job['kind'],method=method,returncode=code,wall_seconds=time.time()-start)
            except Exception as error:
                result=dict(case=job['case'],kind=job['kind'],method=method,stage_error=repr(error),
                    native_status='NO_NATIVE_TERMINAL',wall_seconds=time.time()-start)
            save(folder/'result.json',result)
            print(job['case'],method,result['native_status'],flush=True)
            report(plan)
    count = report(plan)
    save(OUT/'state.json',dict(stage='FIRST_PASS_COMPLETE' if count == len(plan)*len(METHODS) else 'BETWEEN_TRIALS',planned_trials=len(plan)*len(METHODS),measured_trials=count))


if __name__=='__main__':main()
