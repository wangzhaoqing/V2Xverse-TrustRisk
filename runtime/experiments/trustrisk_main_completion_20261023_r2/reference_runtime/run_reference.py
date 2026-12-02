"""70 live-information-gated privileged references, retaining the prior 100 witnesses."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
from qualification import read,write,sha,evidence,verify,MAP_SHA
from check_full import check
from reference_review import prefix_comparison
from opportunity_audit import rows

HERE=Path(__file__).resolve().parent
FAMILIES=['GHO','ULT','IVI','CUT','RTV']


def schedule(pool):
    cases=[x for x in pool['candidates'] if x['physical_label']=='CALLBACK_CONTACT_WITH_PRIVILEGED_REFERENCE']
    if len(cases)!=35 or any(sum(x['family']==f for x in cases)!=7 for f in FAMILIES):
        raise ValueError('Expected seven pinned contact candidates per family')
    bins={f:sorted(x['candidate_id'] for x in cases if x['family']==f) for f in FAMILIES}
    return [(bins[f][i],c) for i in range(7) for f in FAMILIES for c in ['C0','C1']]


def snapshot(root):
    expected=read(HERE/'SOURCE_MODEL_REFERENCE.json');bad=[]
    for rel,h in expected['source'].items():
        if not (root/rel).is_file() or sha(root/rel)!=h:bad.append(rel)
    models=[]
    for original,h in expected['models']:
        rel=original.split('/V2Xverse/',1)[1];p=root/rel
        actual=sha(p) if p.is_file() else 'MISSING';models.append(dict(path=str(p),sha256=actual))
        if actual!=h:bad.append(rel)
    if bad:raise RuntimeError('Source/model identity mismatch: '+str(bad))
    return dict(source=expected['source'],models=models,python=sys.version,platform=platform.platform(),
                original_project_modified=False,formal_freeze=False)


def import_prior(prior,out,jobs):
    pins=read(HERE/'PRIOR_INPUT_LOCK.json');verify(prior,pins)
    manifest=read(prior/'EVIDENCE.sha256.json')
    print('Verifying original 100-cell evidence, including retained raw point files',flush=True)
    verify(prior,manifest)
    old=read(prior/'state.json');summary=read(prior/'summary.json')
    if summary['completed_input_cells']!=100 or summary['error'] is not None or len(old['records'])!=100:
        raise ValueError('Prior input batch is not the reviewed complete batch')
    destination=out/'prior_input';destination.mkdir(exist_ok=True)
    for name in pins:shutil.copy2(prior/name,destination/name)
    case_hashes=read(HERE/'CASE_MANIFEST.json')
    for cid,condition in jobs:
        key=cid+'_'+condition;record=old['records'][key];folder=(prior/record['stage']).resolve()
        if prior not in folder.parents:raise ValueError('Prior stage escapes run')
        label='B_PHY_'+condition;copy=destination/key;copy.mkdir(exist_ok=True)
        for name in ['site.json','opportunity.json',label+'_scene.jsonl']:
            if record['files'].get(name)!=manifest.get(record['stage']+'/'+name):raise ValueError('Prior state/manifest mismatch')
            shutil.copy2(folder/name,copy/name)
        if sha(copy/'site.json')!=case_hashes[cid] or sha(HERE/'cases'/(cid+'.json'))!=case_hashes[cid]:raise ValueError('Prior/current case differs')
    report=dict(status='ORIGINAL_FILE_HASHES_VERIFIED',files=len(manifest),raw_point_files=sum('_native_points/' in p for p in manifest),
                source_state_sha256=sha(prior/'state.json'),preserved_witness_cells=100,
                scope='Filesystem content integrity only; no new point-cloud semantic validation or CARLA replay')
    write(destination/'import_review.json',report)
    return evidence(destination)


def bundle(out):
    excluded=[p.relative_to(out).as_posix() for p in sorted(out.rglob('*')) if p.is_file() and any(x.endswith('_native_points') for x in p.parts)]
    write(out/'BUNDLE_SCOPE.json',dict(excluded_raw_point_files=excluded,raw_data_retained_on_server=True,
          original_full_evidence_manifest='EVIDENCE.sha256.json',scope='All non-point evidence included; raw point arrays retained at original run path'))
    write(out/'EVIDENCE.sha256.json',evidence(out))
    archive=out.with_name(out.name+'_review_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]+'.tar.gz')
    with tarfile.open(str(archive),'w:gz') as tf:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and not any(x.endswith('_native_points') for x in p.parts):
                tf.add(str(p),arcname=out.name+'/'+p.relative_to(out).as_posix(),recursive=False)
    digest=sha(archive);archive.with_suffix(archive.suffix+'.sha256').write_text(digest+'  '+archive.name+'\n')
    print(str(archive),flush=True)
    print('SHA256 '+digest,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True)
    p.add_argument('--prior-results');p.add_argument('--port',type=int,default=41000)
    p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');p.add_argument('--resume',action='store_true')
    args=p.parse_args();root=Path(args.root).resolve();out=Path(args.out).resolve()
    from verify_package import main as package_check
    package_check();jobs=schedule(read(HERE/'PHYSICAL_POOL_50.json'))
    if not (args.execute and args.exclusive_world):
        print('Plan: 35 pinned contact candidates x C0/C1 = 70 live-gated privileged references; five families round-robin. No CARLA connection, no method tuning.');return
    if args.resume and args.prior_results:p.error('Use --resume alone with the pinned imported evidence')
    lock=dict(package_sha256=sha(HERE/'FILES.sha256'),root=str(root),port=args.port)
    if args.resume:
        state=read(out/'state.json')
        if state['lock']!=lock:raise ValueError('Resume package/root/port mismatch')
        if state.get('prior_files'):
            verify(out/'prior_input',state['prior_files'])
            verify(out/'prior_input',read(HERE/'PRIOR_INPUT_LOCK.json'))
        for r in state['records'].values():verify(out/r['stage'],r['files'])
        for r in state.get('failed_attempts',[]):verify(out/r['stage'],r['files'])
    else:
        if not args.prior_results:p.error('--prior-results must point to the original 100-cell input result directory')
        prior=Path(args.prior_results).resolve()
        if prior==out or prior in out.parents or out in prior.parents:raise ValueError('Prior and output must be separate')
        out.mkdir(parents=True,exist_ok=False)
        state=dict(lock=lock,prior=str(prior),records={},attempts=[],failed_attempts=[])
    write(out/'state.json',state);error=None
    try:
        if not state.get('prior_files'):
            state['prior_files']=import_prior(Path(state['prior']),out,jobs);write(out/'state.json',state)
        write(out/'environment.json',snapshot(root))
        identity=read(out/'prior_input/carla_identity.json')
        import carla
        client=carla.Client('127.0.0.1',args.port);client.set_timeout(60.)
        def idle():
            world=client.get_world()
            if any(a.type_id.startswith(('vehicle.','walker.','sensor.')) for a in world.get_actors()):raise RuntimeError('World occupied; no actors deleted')
            actual=dict(client=client.get_client_version(),server=client.get_server_version(),map_sha256=hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest())
            if actual!=identity:raise RuntimeError('CARLA/map differs from reviewed input run')
            write(out/'carla_identity.json',actual)
        idle()
        for cid,condition in jobs:
            key=cid+'_'+condition
            if key in state['records']:continue
            idle();attempt=1+sum(r['key']==key for r in state['attempts']);stage=key+'_a'+str(attempt);folder=out/stage
            state['attempts'].append(dict(key=key,stage=stage));write(out/'state.json',state)
            print('Live information reference '+key,flush=True)
            env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None)
            with (out/(stage+'_launcher.log')).open('x') as log:
                proc=subprocess.run([sys.executable,str(HERE/'run_input_cell.py'),'--root',str(root),'--out',str(folder),'--site',str(HERE/'cases'/(cid+'.json')),'--method','B_PHY','--condition',condition,'--port',str(args.port)],env=env,stdout=log,stderr=subprocess.STDOUT)
            summary=read(folder/'smoke_summary.json') if (folder/'smoke_summary.json').exists() else {}
            if proc.returncode or summary.get('status')!='INFORMATION_REFERENCE_COMPLETE':
                state['failed_attempts'].append(dict(key=key,stage=stage,returncode=proc.returncode,files=evidence(folder) if folder.exists() else {}));write(out/'state.json',state)
                raise RuntimeError('Reference execution/interface incomplete: '+key+'; preserved and stopped')
            idle();r=summary['results'][0];reference=r['information_reference'];release=reference['first_reference_action']
            label='B_PHY_'+condition
            comparison=prefix_comparison(rows(folder/(label+'_scene.jsonl')),rows(out/'prior_input'/key/(label+'_scene.jsonl')),None if release is None else release['frame'])
            write(folder/'coast_prefix_comparison.json',comparison)
            if check(root)['mismatches']:raise RuntimeError('Original source changed')
            state['records'][key]=dict(stage=stage,candidate_id=cid,condition=condition,result=r,prefix=comparison,files=evidence(folder));write(out/'state.json',state)
        write(out/'final_environment.json',snapshot(root))
    except Exception as exc:
        error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        results=[dict(candidate_id=r['candidate_id'],condition=r['condition'],outcome=r['result']['outcome'],reference=r['result']['information_reference'],prefix=r['prefix']) for r in state['records'].values()]
        from collections import Counter
        write(out/'summary.json',dict(scope='Live information-gated PRIVILEGED reference; no method scores or automatic legal/stratum approval',planned_reference_cells=70,completed_reference_cells=len(results),results=results,error=error,execution_completed=error is None and len(results)==len(jobs),status_counts=dict(Counter(r['reference']['status'] for r in results)),prior_witness_cells_retained=100,old_input_cells_rerun=0,new_live_model_reference_cells=len(results),formal_main_runs=0,formal_recovery_runs=0,G0_G1='NOT_APPROVED',pending=['risk strata','target full-body surface and priority review','unseen layout calibration','method startup contract and formal freeze']))
        bundle(out)
    if error:raise SystemExit(2)


if __name__=='__main__':main()
