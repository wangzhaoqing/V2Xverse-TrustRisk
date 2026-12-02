"""Re-audit R2 native evidence and publish derived reports with preserved originals."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT/'experiments/risk_field_decision'
sys.path.insert(0, str(RESEARCH))
from field_campaign import measure, save
from compare import summarize
from trial_result import write_comparison

CASE = ('R2A_F01', 'C1')
TRIAL = HERE/'trials/p22'/CASE[0]/CASE[1]
RUN = TRIAL/'run'
DEST = HERE/'analysis_freeze/p22_r2_junction_reaudit'
ORIGINAL = DEST/'original_derived'
STAGE = DEST/'corrected_derived'
RECEIPT = DEST/'recovery.json'
OLD_AUDIT = '51d7d6519c6bb726f48a9f13ffe465c35b3200785638338fd7b4d076e3fdcdca'
ORIGINAL_MANIFEST = '532f622a7e5914fa863afa14ccff49fbd962e48beec8c820355c9a21589c70ed'
NUMBER = re.compile(rb'"heading_dot_lane"\s*:\s*([-+.\dEe]+)')
PUBLISH = ('run/campaign_formal_endpoint.json', 'run/campaign_recovery_availability.json',
           'run/campaign_recovery_task.json','run/field_audit.json','run/measurement.json',
           'run/bev_capture/alignment_audit.json','comparison.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def immutable(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(path.read_bytes()==content, 'Different archived file: '+str(path))
    else:
        with path.open('xb') as f:
            f.write(content)


def lock_json(path, record):
    immutable(path, (json.dumps(record,indent=2,sort_keys=True)+'\n').encode())


def check_hashes(folder, identity):
    for name, value in identity.items():
        require(sha(folder/name)==value,'Recorded source changed: '+str(folder/name))


def check_inputs(expected_audit):
    require(sha(ORIGINAL/'identity.json')==ORIGINAL_MANIFEST, 'Original derived manifest changed')
    original_hashes=read(ORIGINAL/'identity.json')['files']
    check_hashes(ORIGINAL,original_hashes)
    for name,h in original_hashes.items():
        live=sha(TRIAL/name)
        require(live==h or (STAGE/name).is_file() and live==sha(STAGE/name), 'Unexpected working derived file: '+name)
    require(sha(RESEARCH/'progressive_audit.py')==expected_audit and expected_audit!=OLD_AUDIT,
            'Re-auditor differs from reviewed source')
    before=HERE/'analysis_freeze/p22_before_trial'
    frozen=read(before/'identity.json')
    require(sha(before/'progressive_audit.py')==OLD_AUDIT, 'Original auditor differs')
    for name in ('compare.py','observed_surface.py','field_campaign.py','bev/audit_capture.py','run_cell.py'):
        path=RESEARCH/name
        require(sha(path)==frozen[str(path.relative_to(ROOT))],'Unexpected changed analysis input: '+name)
    for name in ('trial_result.py','compare_p22_p12.py','report_trials.py','trajectory_metrics.py'):
        require(sha(HERE/name)==frozen[str((HERE/name).relative_to(ROOT))],'Report input changed: '+name)
    policy=HERE/'policies/p22'
    identity=read(policy/'identity.json')
    require(len(identity)==36 and read(TRIAL/'command.json')['policy_identity']==identity,'P22 policy changed')
    check_hashes(policy,identity);check_hashes(RUN,read(RUN/'development_identity.json')['sha256'])
    native=read(RUN/'evaluator_process.json')
    require(native['status']=='EXITED' and native['returncode']==0 and native['command'][3]=='41000'
            and native['stdout_sha256']==sha(RUN/'evaluator.log'),'Invalid original evaluator exit')
    old=read(ORIGINAL/'run/measurement.json')
    require(old['revision']=='p22' and old['returncode']==2 and old['formal']['errors']==['RUNTIME_EVIDENCE_INCOMPLETE']
            and old['field_audit_sha256']==sha(ORIGINAL/'run/field_audit.json') and
            {k for k,v in old['checks'].items() if not v}=={'junction_road_rebuilt'},'Unexpected native/run status')
    return native,old


def raw_files(native):
    external=Path(native['result_root']).resolve()
    require(external.parent==ROOT/'results', 'Invalid native result directory')
    files=[p for p in (list(TRIAL.rglob('*'))+list(external.rglob('*'))) if p.is_file()
           and '__pycache__' not in p.parts and p.suffix!='.pyc' and p not in [TRIAL/n for n in PUBLISH]]
    require(len(list(external.rglob('results.json')))>=1 and any((RUN/'carla_recording').glob('*.log')),
            'Native result or recording is absent')
    return {str(p):sha(p) for p in sorted(files)}


def scan_all(order):
    result=[]
    for case,condition in order:
        src=HERE/'trials/p22'/case/condition
        old=(ORIGINAL if (case,condition)==CASE else src)/'comparison.json'
        values=read(old);original_pass=all(values['checks'].values())
        require(original_pass==((case,condition)!=CASE),'Unexpected previous acceptance')
        n=above=0;maximum=None;digest=hashlib.sha256()
        with (src/'run/field_frames.jsonl').open('rb') as stream:
            for line in stream:
                digest.update(line)
                matches=list(NUMBER.finditer(line))
                require(len(matches)==line.count(b'"heading_dot_lane"'),'Unrecognised recorded heading representation')
                for match in matches:
                    value=float(match[1]);require(math.isfinite(value),'Nonfinite lane heading')
                    n+=1;above+=int(value>1.+1e-9)
                    maximum=value if maximum is None else max(value,maximum)
        require((above>0)==((case,condition)==CASE),'Unexpected affected condition')
        result.append(dict(case=case,condition=condition,checked_values=n,above_old_bound=above,maximum=maximum,
                           original_comparison_sha256=sha(old),field_frames_sha256=digest.hexdigest()))
    return result


def verify_unchanged(old,new,changed):
    # The stored result uses JSON string keys for the numeric per-level histogram.
    # Compare the exact representation consumed by reports, including all values.
    new=json.loads(json.dumps(new, allow_nan=False))
    require({k:v for k,v in old.items() if k not in changed}==
            {k:v for k,v in new.items() if k not in changed},
            'Unrelated recorded values changed: '+str([k for k in set(old)|set(new) if k not in changed and old.get(k)!=new.get(k)]))


def copy_sources(expected):
    frozen=[Path(__file__),RESEARCH/'progressive_audit.py',RESEARCH/'test_progressive_audit.py']
    for p in frozen:
        immutable(DEST/'sources'/p.name,p.read_bytes())
    lock_json(DEST/'sources/identity.json',{str(p.relative_to(ROOT)):sha(p) for p in frozen})


def evaluate(native,old,order):
    import carla
    request=carla.Client('127.0.0.1',41000);request.set_timeout(20)
    require(request.get_client_version()==request.get_server_version()=='784d9b9f','Incorrect local CARLA build')
    road=request.get_world().get_map()
    require(hashlib.sha256(road.to_opendrive().encode()).hexdigest()==sha(RUN/'Town05_geometry.xodr'),
            'Original project server map differs from archived public road')
    original_report=read(ORIGINAL/'run/field_audit.json')
    cached=STAGE/'run/field_audit.json'
    provenance=STAGE/'audit_cache_sources.json'
    pinned=dict(audit_sha256=sha(RESEARCH/'progressive_audit.py'),inputs_sha256=sha(DEST/'source_inputs.json'))
    if cached.is_file() and provenance.is_file():
        reference=read(provenance)
        require(reference==dict(pinned,summary_sha256=sha(cached)), 'Invalid staged re-audit cache identity')
        summary=read(cached)
    else:
        summary=summarize(RUN)
        save(cached,summary)
        lock_json(provenance,dict(pinned,summary_sha256=sha(cached)))
    verify_unchanged(original_report,summary,{'checks','progressive'})
    verify_unchanged(original_report['progressive'],summary['progressive'],{'errors','junction_road_rebuilt'})
    require(set(original_report['checks'])==set(summary['checks']) and all(summary['checks'].values()) and
            not summary['progressive']['errors'],'R2 full field audit failed')
    witnesses=[dict(step=item['step'],**witness) for item in summary['progressive']['junction_road_rebuilt']
               for witness in item.get('exact_lane_heading_rechecks',[])]
    require({w['step'] for w in witnesses}=={288,320} and len(witnesses)==2 and
            all(w['map_sha256']==sha(RUN/'Town05_geometry.xodr') and w['raw_dot']>1.+1e-9 and
                .25<=w['normalized_dot']<=1.+1e-9 for w in witnesses),'Missing or different junction heading witnesses')
    lock_json(DEST/'heading_witnesses.json',witnesses)

    # Redirect only the original three endpoint output writes. All input reads,
    # embedded absolute source identities and verified measurement logic stay canonical.
    def derived(path,value):
        name=path.relative_to(TRIAL).as_posix()
        require(name in PUBLISH,'Unrecognised derived output: '+name)
        (STAGE/name).parent.mkdir(exist_ok=True,parents=True)
        save(STAGE/name,value)
    with patch('campaign.save',derived):
        result=measure(RUN,road,summary=summary)
    require(result['safe'] and result['task']['safe_hold_completed'] and result['task_complete'] and
            result['formal']['endpoint_complete'] and not result['task']['dangerous_release_observed'],
            'Original native evidence did not satisfy the frozen SAFE_HOLD endpoint')
    excluded={'checks','progressive','task','formal','field_audit_sha256','task_complete','evidence_ok','revision','folder','returncode'}
    verify_unchanged(old,result,excluded)
    effective_code=(3 if result['native_status']!='Completed' or any(result['collisions'].values()) else 0)
    result.update(revision='p22',folder=str(RUN),returncode=old['returncode'],
                  original_run_cell_returncode=old['returncode'],recomputed_run_cell_returncode=effective_code,
                  original_native_returncode=native['returncode'],audit_recovered=True,
                  recovery_provenance=str(DEST/'source_inputs.json'),field_audit_sha256=sha(STAGE/'run/field_audit.json'))
    derived(RUN/'measurement.json',result)
    baseline=ROOT/'results/field_planning_20261113_r19'/CASE[0]/CASE[1]/'r19'
    with patch('trial_result.save',derived):
        comparison=write_comparison(TRIAL,result,baseline,effective_code==0 or effective_code==3 and result['task_complete'],True)
    require(all(comparison['checks'].values()) and comparison['bev']==read(ORIGINAL/'comparison.json')['bev'],
            'Recomputed comparison or BEV alignment failed')
    return len(witnesses)


def publish(order):
    # The receipt is the commit marker. Re-entry completes an interrupted
    # publication idempotently. Raw input files never participate in replacement.
    for name in PUBLISH:
        path=TRIAL/name; source=STAGE/name
        if sha(path)!=sha(source):
            require(sha(path)==sha(ORIGINAL/name),'Refusing to replace unexpected derived output: '+name)
            temp=path.with_suffix('.reaudit.tmp');shutil.copyfile(source,temp);os.replace(temp,path)
    recovery_state=read(RECEIPT); recovery_state.update(status='MEASUREMENT_PUBLISHED',
        comparison_sha256=sha(TRIAL/'comparison.json'))
    save(RECEIPT,recovery_state)
    archive=DEST/'original_trajectory_reports'
    keep=HERE/'trajectory_metrics_p22.json'
    if not (archive/keep.name).exists():
        immutable(archive/keep.name,keep.read_bytes())
    for f in (HERE/'trajectory_quality/p22'/CASE[0]/CASE[1]).glob('actual_*.json'):
        a=read(f)
        if not a['comparison_all_checks_pass']:
            require(a['sources']['comparison']['sha256']==sha(ORIGINAL/'comparison.json'),'Unknown original trajectory receipt')
            immutable(archive/f.name,f.read_bytes());f.unlink()
    subprocess.run([sys.executable,str(HERE/'trajectory_metrics.py'),'--revision','p22'],check=True)
    save(HERE/'progress.json',dict(revision='p22',status='TRIALS_COMPLETE',passed=order,remaining=[],
                                    audit_recovery=str(RECEIPT),original_failed_comparison_sha256=sha(ORIGINAL/'comparison.json')))
    subprocess.run([sys.executable,str(HERE/'finish_p22.py')],cwd=str(HERE),check=True)
    report=read(HERE/'p22_vs_p12.json')
    require(report['safety']['status']=='FORMAL_ALL_SEVEN_PASSED' and report['efficiency']['status']=='PASSED',
            'Formal report or efficiency gate failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-sha256',required=True)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    native,old=check_inputs(args.audit_sha256)
    order=read(HERE/'P22_ORDER.json')['cells']
    if args.verify_only:
        print('Source identities, original derived archive and native receipt verified.');return
    copy_sources(args.audit_sha256)
    state=dict(status='RUNNING',auditor_sha256=args.audit_sha256,original_auditor_sha256=OLD_AUDIT,
               case=list(CASE),original_archive_sha256=ORIGINAL_MANIFEST,simulator_ticks=0)
    if RECEIPT.exists() and read(RECEIPT)['status']=='RELEASE_SMOKE_PENDING':
        return
    save(RECEIPT,state)
    try:
        current=read(HERE/'CURRENT_WORK.json')
        current.update(status='R2_AUDIT_RECOVERY',current=CASE,failed=None,current_revision='P22 R2 offline junction-evidence recheck')
        save(HERE/'CURRENT_WORK.json',current)
        before=raw_files(native)
        scans=scan_all(order)
        lock_json(DEST/'source_inputs.json',dict(raw_files_sha256=before,cases=scans,policy_identity_sha256=
                  sha(HERE/'policies/p22/identity.json'),scope='Only R2 exercised the corrected condition on recorded heading dots. Other six satisfy original branch on every logged road body.'))
        for sub in ('run/bev_capture',):
            (STAGE/sub).mkdir(exist_ok=True,parents=True)
        witnesses=evaluate(native,old,order)
        require(raw_files(native)==before,'Original native records changed during re-audit')
        lock_json(DEST/'staged_outputs.json',{n:sha(STAGE/n) for n in PUBLISH})
        publish(order)
        state.update(status='RELEASE_SMOKE_PENDING',comparison_sha256=sha(TRIAL/'comparison.json'),
                     report_sha256=sha(HERE/'report_p22.json'),efficiency_comparison_sha256=sha(HERE/'p22_vs_p12.json'),
                     numeric_witness_records=witnesses,raw_hashes_reverified=True)
    except BaseException:
        state.update(status='FAILED',error=traceback.format_exc())
        save(RECEIPT,state)
        raise
    save(RECEIPT,state)


if __name__=='__main__':
    main()
