"""Sequential, failure-inclusive CARLA campaign with immutable policy snapshots."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

from compare import digest, read, rows, summarize
from check_optimization import encounter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FREEZE = ROOT / 'results/trustrisk_main_completion_r4_20261028_021930/freeze'
FILES = ('risk_field.py', 'planning.py', 'live_policy.py', 'route_progress.py')
DEVELOPMENT = ('GHO_Q09', 'CUT_Q01', 'IVI_Q01', 'ULT_Q01', 'RTV_Q01',
               'R1A_F01', 'R2A_F01', 'R3A_F01')
VALIDATION = ('GHO_Q12', 'CUT_Q06', 'IVI_Q09', 'ULT_Q08', 'RTV_Q08', 'GHO_HOLDOUT_01')


def save(path, data):
    # A read-only reporting process may refresh aggregate JSON while a cell ends.
    # Unique temporary names avoid one writer removing another writer's temp.
    with tempfile.NamedTemporaryFile(mode='w',dir=str(path.parent),prefix=path.name+'.',
                                     suffix='.tmp',delete=False,encoding='utf8') as stream:
        temp=Path(stream.name)
        try:stream.write(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
        except Exception:
            temp.unlink();raise
    temp.replace(path)


def freeze(destination, source):
    if not destination.exists():
        destination.mkdir(parents=True)
        names = FILES + (('single_source.py',) if (source/'single_source.py').exists() else ())
        for name in names:
            shutil.copyfile(str(source/name), str(destination/name))
        save(destination/'identity.json', {n: digest(destination/n) for n in names})
    identity = read(destination/'identity.json')
    if (set(identity) != {p.name for p in destination.glob('*.py')}
            or identity != {n: digest(destination/n) for n in identity}):
        raise ValueError('Policy snapshot was modified')
    return identity


def recovery_task(folder, case, scene, records, end, evidence_ok, condition):
    """Apply the original offline recovery endpoint, never feed GT to a policy."""
    sys.path.insert(0, str(FREEZE/'runtime'))
    from formal_metrics import evaluate as formal_evaluate
    from independent_evaluator import evaluate as availability_evaluate
    from recovery_endpoints import evaluate as recovery_evaluate
    from terminal_review import blocked_terminal, timed_out_terminal
    terminal=end.get('terminal') or {}
    outcome=terminal.get('reason') or ('ROUTE_COMPLETED' if records[0]['status']=='Completed'
        else 'EVALUATOR_BLOCKED' if blocked_terminal(records)
        else 'EVALUATOR_TIMEOUT' if timed_out_terminal(records) else 'UNRECOGNIZED')
    receipt=folder/'native_terminal_receipt.json'
    formal=formal_evaluate(records,end,outcome,read(receipt) if receipt.exists() else {},scene,evidence_ok)
    availability=availability_evaluate(case,scene,rows(folder/('M2_'+condition+'_common_input.jsonl')),
                                      outcome,end.get('collision_events',[]))
    task=recovery_evaluate(case,scene,rows(folder/('M2_'+condition+'_road_occupancy.jsonl')),formal,availability)
    save(folder/'campaign_formal_endpoint.json',formal)
    save(folder/'campaign_recovery_availability.json',availability)
    save(folder/'campaign_recovery_task.json',task)
    return task,formal


def task_complete(result):
    task=result.get('recovery_task')
    if not task:
        return result['safe_complete']
    # The legacy progress endpoint can accept initial motion followed by a block.
    # Preserve its raw result, but do not count that as completing this campaign.
    return bool(result['evidence_ok'] and task['prescribed_task_completed'] and
                (task['task']=='SAFE_HOLD' or result['safe_complete']))


def stop_bouts(scene):
    """Fixed 20 Hz scene: exactly ten stopped frames are half a second."""
    bouts=[];frames=0
    for row in scene:
        if not row['staging'] and row['ego']['speed']<.15:frames+=1
        else:
            if frames>=10:bouts.append(frames*.05)
            frames=0
    if frames>=10:bouts.append(frames*.05)
    return bouts


def measure(folder, case, condition, revision, code):
    result = dict(case=case, condition=condition, revision=revision, runner_exit=code,analysis_version=3,
                  family=read(FREEZE/'cases'/(case+'.json'))['family'], folder=str(folder),
                  evidence_ok=False, completed=False, collision_events=None,
                  native_started=(folder/'evaluator_process.json').exists())
    result['policy_sha256'] = read(folder.parent.parent/'policies'/revision/'identity.json')
    try:
        summary = summarize(folder)
        result.update(summary)
        result['evidence_ok'] = all(summary['checks'].values())
        result['completed'] = summary['native_status']=='Completed' and summary['route_pct']==100
        result['collision_events'] = sum(summary['collisions'].values())
        result['encounter'] = encounter(folder, condition)
        records = [r for f in Path(read(folder/'evaluator_process.json')['result_root']).rglob('results.json')
                   for r in read(f)['_checkpoint']['records']]
        result['infractions'] = {k: len(v) for k,v in records[0]['infractions'].items()}
        prog = rows(folder/'route_progress.jsonl')
        result['progress_gates'] = dict(Counter(r['gate'] for r in prog))
        result['progress_selections'] = sum(r['final']=='public_progress+bounded_progress' for r in prog)
        risk = rows(folder/'risk_decisions.jsonl')
        result['final_reasons'] = dict(Counter(r['final_reason'] for r in risk))
        result['levels'] = dict(Counter(r['level'] for r in risk))
        scene = rows(folder/('M2_'+condition+'_scene.jsonl'))
        target = [r['target'] for r in scene if r.get('target')]
        import math
        result['target_travel_m'] = sum(math.hypot(b['x']-a['x'], b['y']-a['y']) for a,b in zip(target,target[1:]))
        result['triggered'] = any(r['active'] for r in scene)
        from shapely.geometry import Polygon
        def body(s):
            cs,sn=math.cos(math.radians(s['yaw'])),math.sin(math.radians(s['yaw']))
            return Polygon([(s['x']+x*cs-y*sn,s['y']+x*sn+y*cs)
                for x,y in ((-s['ex'],-s['ey']),(s['ex'],-s['ey']),
                            (s['ex'],s['ey']),(-s['ex'],s['ey']))])
        gaps=[body(r['ego']).distance(body(r['target'])) for r in scene if r['active'] and not r['staging']]
        result['min_active_body_gap_m'] = min(gaps) if gaps else None
        bouts=stop_bouts(scene)
        result['stop_bouts_ge_half_second'] = len(bouts)
        result['longest_stop_s'] = max(bouts) if bouts else 0.
        result['scene_end'] = read(folder/('M2_'+condition+'_scene_end.json'))
        terminal=folder/('M2_'+condition+'_terminal.json')
        result['scene_valid'] = not (terminal.exists() and
            str(read(terminal).get('reason','')).startswith('INVALID_'))
        result['checks']['valid_scene'] = result['scene_valid']
        if (folder/'single_source.py').exists():
            audit=rows(folder/'single_source_audit.jsonl')
            result['checks']['single_head_exact'] = bool(audit) and all(all(r['equal'].values()) for r in audit)
            result['single_source_audit'] = audit
        if (folder/'shadow_progress.jsonl').exists():
            shadow=rows(folder/'shadow_progress.jsonl')
            result['checks']['shadow_confirmation'] = all(r['ready'] and r['confirmed']>=3 and r['gate']=='clear'
                for r in shadow if r['kind']=='POOL' and r['appended'])
            result['shadow_selections'] = sum(r['kind']=='SELECTION' and r['changed'] for r in shadow)
        if (folder/'anticipation.jsonl').exists():
            anticipation=rows(folder/'anticipation.jsonl')
            evidence=[r for r in anticipation if r['kind']=='EVIDENCE']
            lane=[r for r in anticipation if r['kind']=='LANE_FIELD']
            result['anticipation_confirmed_frames']=sum(r['confirmed'] for r in evidence)
            result['checks']['anticipation_confirmation']=all(r['fresh'] and
                r['duration']+1e-6>=r['required_duration'] for r in evidence if r['confirmed'])
            result['checks']['anticipation_independent_veto']=all(r['native_admissible'] and r['boundary']
                and r['road'] and r['fresh'] and r['peak']<.18 for r in lane if r['final_admissible'])
        site=read(FREEZE/'cases'/(case+'.json'))
        if 'recovery_schedule' in site:
            task,formal=recovery_task(folder,site,scene,records,result['scene_end'],
                                     all(result['checks'].values()),condition)
            result['recovery_task']=task
            result['checks']['recovery_endpoint']=formal['endpoint_complete']
        result['evidence_ok'] = all(result['checks'].values())
    except Exception:
        result['analysis_error'] = traceback.format_exc()
        result['evidence_ok'] = False
    result['safe_complete'] = bool(result['evidence_ok'] and result['completed']
                                   and result['collision_events']==0 and not result.get('overlap_frames')
                                   and not any(result.get('infractions',{}).values()))
    result['prescribed_task_complete'] = task_complete(result)
    save(folder/'campaign_cell.json', result)
    return result


def aggregate(output):
    records = [read(p) for p in sorted(output.glob('*/*/campaign_cell.json'))]
    groups = {}
    for revision in sorted({r['revision'] for r in records}):
        selected = [r for r in records if r['revision']==revision]
        valid = [r for r in selected if r['evidence_ok']]
        successful = [r for r in valid if r['safe_complete']]
        groups[revision] = dict(attempted=len(selected), evidence_valid=len(valid),
            native_started=sum(r.get('native_started',bool(r.get('native_status'))) for r in selected),
            safe_complete=sum(r['safe_complete'] for r in selected),
            prescribed_task_complete=sum(r.get('prescribed_task_complete',r['safe_complete']) for r in selected),
            native_completed=sum(r['completed'] for r in selected),
            collided=sum((r['collision_events'] or 0)>0 for r in selected),
            safe_complete_rate=sum(r['safe_complete'] for r in selected)/len(selected),
            mean_game_s_success_only=(sum(r['game_s'] for r in successful)/len(successful) if successful else None),
            failed=[r['case']+'_'+r['condition'] for r in selected if not r['safe_complete']])
    save(output/'summary.json', dict(groups=groups, records=records,
        interpretation='Unpaired times are conditional on success; failed/incomplete runs stay in the denominator.'))
    keys=('revision','case','condition','family','runner_exit','native_started','evidence_ok','safe_complete',
          'prescribed_task_complete','native_status',
          'route_pct','collision_events','overlap_frames','game_s','stationary_after_staging_s','wall_s',
          'min_active_body_gap_m','stop_bouts_ge_half_second','longest_stop_s',
          'target_travel_m','triggered','progress_selections','folder')
    with tempfile.NamedTemporaryFile(mode='w',newline='',dir=str(output),prefix='cells.',
                                     suffix='.tmp',delete=False,encoding='utf8') as stream:
        csv_temp=Path(stream.name)
        writer=csv.DictWriter(stream,keys,extrasaction='ignore'); writer.writeheader();writer.writerows(records)
    csv_temp.replace(output/'cells.csv')
    return groups


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--split',choices=['development','validation'],default='development')
    p.add_argument('--policy-dir',type=Path,default=HERE)
    p.add_argument('--cases',nargs='+')
    p.add_argument('--conditions',nargs='+',choices=['C0','C1'],default=['C0','C1'])
    p.add_argument('--port',type=int,default=41000)
    p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--refresh-metrics',action='store_true',help='Reanalyse completed native records without launching CARLA')
    a=p.parse_args(); out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.refresh_metrics:
        for path in sorted(out.glob('*/*/campaign_cell.json')):
            old=read(path)
            if (path.parent/'evaluator_process.json').exists():
                measure(path.parent,old['case'],old['condition'],old['revision'],old['runner_exit'])
        print(json.dumps(aggregate(out),indent=2));return
    if a.summarize_only:
        print(json.dumps(aggregate(out),indent=2));return
    snapshot=out/'policies'/a.revision
    identity=freeze(snapshot,a.policy_dir.resolve())
    cases=a.cases or (DEVELOPMENT if a.split=='development' else VALIDATION)
    manifest=out/'design.json'
    design=dict(development=DEVELOPMENT,validation=VALIDATION,conditions=['C0','C1'],
                map='Town05',case_manifest_sha256=digest(FREEZE/'runtime/CASE_MANIFEST.json'),
                scope='Parameter variants within five scene families; not independent maps/seeds.')
    if not manifest.exists():save(manifest,design)
    dest=out/a.revision;dest.mkdir(exist_ok=True)
    import carla
    c=carla.Client('127.0.0.1',a.port); c.set_timeout(60)
    for case in cases:
        for condition in a.conditions:
            folder=dest/(case+'_'+condition)
            if folder.exists():
                if (folder/'campaign_cell.json').exists():
                    old=(read(folder/'development_identity.json')['sha256']
                         if (folder/'development_identity.json').exists()
                         else read(folder/'campaign_cell.json')['policy_sha256'])
                    if any(old[n]!=h for n,h in identity.items()):raise ValueError('Resume identity mismatch')
                    continue
                raise ValueError('Incomplete existing cell requires explicit review: '+str(folder))
            world=c.get_world()
            if world.get_settings().synchronous_mode:world.tick()
            if any(x.type_id.startswith(('vehicle.','walker.','sensor.')) for x in world.get_actors()):
                raise RuntimeError('Dedicated CARLA instance has residual actors; refusing world reset')
            c.load_world('Town05')
            state=dict(revision=a.revision,split=a.split,case=case,condition=condition,status='RUNNING',started=time.time())
            save(out/'state.json',state)
            command=['bash',str(ROOT/'scripts/with_legacy_paths.sh'),sys.executable,str(HERE/'run_cell.py'),
                     '--optimize','--case',case,'--condition',condition,'--port',str(a.port),
                     '--policy-dir',str(snapshot),'--out',str(folder)]
            with (dest/(folder.name+'.log')).open('x') as log:
                process=subprocess.Popen(command,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try: code=process.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=30)
                    save(out/'state.json',dict(state,status='WALL_TIMEOUT'))
                    raise RuntimeError('Cell exceeded 30 min; retain evidence and inspect server before continuing')
            if not folder.exists():folder.mkdir()
            result=measure(folder,case,condition,a.revision,code)
            save(out/'state.json',dict(state,status='FINISHED',returncode=code))
            aggregate(out)
            print(json.dumps({k:result.get(k) for k in ('revision','case','condition','evidence_ok','native_status',
                'route_pct','collision_events','game_s','stationary_after_staging_s')}),flush=True)
    save(out/'state.json',dict(revision=a.revision,split=a.split,status='BATCH_FINISHED'))


if __name__=='__main__':
    main()
