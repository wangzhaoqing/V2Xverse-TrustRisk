"""Reuse sealed closeout evidence, replay geometry read-only, run one GHO layout."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from suite_io import read,write,sha,verify,archive
from opendrive_surface import Corridor,audit_rows,MAP_SHA
HERE=Path(__file__).resolve().parent


def verify_parent(root,previous,package):
    binding=read(HERE/'PARENT_BINDING.json')
    for path,key in [(previous/'EVIDENCE.sha256.json','evidence_manifest_sha256'),
                     (previous/'state.json','state_sha256'),(previous/'summary.json','summary_sha256'),
                     (package/'MANIFEST.sha256.json','package_manifest_sha256')]:
        if sha(path)!=binding[key]:raise ValueError('Previous receipt identity mismatch: '+str(path))
    verify(previous,read(previous/'EVIDENCE.sha256.json'))
    verify(package,read(package/'MANIFEST.sha256.json'))
    state=read(previous/'state.json');summary=read(previous/'summary.json')
    if state['source_model_identity']!=binding['source_model_identity']:raise ValueError('Previous source/model differs')
    if state['lock']['root']!=str(root) or state['lock']['package']!=binding['package_manifest_sha256']:
        raise ValueError('Previous root/package binding mismatch')
    expected_attempts={'terminal_M0_C1','terminal_M1_C1','holdout_GHO'}|{'physical_'+i['candidate_id'] for i in read(package/'RECOVERY_30.json')['instances']}
    if {a['key'] for a in state['attempts']}!=expected_attempts or len(state['attempts'])!=33:
        raise ValueError('Unexpected prior attempt set')
    for a in state['attempts']:
        if not a.get('sealed'):raise ValueError('Unsealed previous work')
        verify(previous/a['key'],a['files'])
        if sha(previous/(a['key']+'.log'))!=a['log_sha256']:raise ValueError('Prior launcher log changed')
        if a['key']!='holdout_GHO' and a['returncode']!=0:raise ValueError('Prior completed cell failed')
    if not summary['native_terminal_gate'] or summary['recovery_physical_completed']!=30 or summary['recovery_physical_passed']!=25:
        raise ValueError('Prior closeout status differs from audited receipt')
    for name in ['terminal_M0_C1','terminal_M1_C1']:
        folder=previous/name
        if read(folder/'runtime_checks.json')['failed'] or read(folder/'evaluator_process.json')['returncode']!=0 or read(folder/'formal_endpoint.json')['errors']:
            raise ValueError('Prior native terminal evidence incomplete')
    return state


def replay_recovery(previous,package,out,geometry):
    corridor=Corridor(geometry);records=[]
    folder=out/'surface_replay';folder.mkdir()
    for item in read(package/'RECOVERY_30.json')['instances']:
        cid=item['candidate_id'];prior=previous/('physical_'+cid)
        summary=read(prior/'summary.json');case=read(package/item['case_file'])
        if read(prior/'probe/case.json')!=case['physical_reference_case'] or sha(package/item['case_file'])!=item['case_sha256']:
            raise ValueError('Recovery physical case mismatch: '+cid)
        if summary['errors'] or summary['report']['cleanup_errors'] or not summary['report']['execution_complete']:
            raise ValueError('Recovery execution incomplete: '+cid)
        record=dict(candidate_id=cid,state=item['state'],prior_summary_sha256=sha(prior/'summary.json'),
                    raw_surface_passed=summary['checks']['sampled_driving_surface'],
                    physical_substrate_accepted=summary['physical_reference_passed'],
                    basis='ORIGINAL_SEALED_RAW_SURFACE',formal_qualified=False)
        if item['state']=='R3A':
            path=prior/'probe/frames.jsonl'
            rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
            if len(rows)!=summary['report']['frames'] or any(b['frame']!=a['frame']+1 or abs(b['elapsed']-a['elapsed']-.05)>.001 for a,b in zip(rows,rows[1:])):
                raise ValueError('Recorded frame/time mismatch: '+cid)
            report=audit_rows(corridor,rows);report['trajectory_sha256']=sha(path)
            write(folder/(cid+'.json'),report)
            other_checks=all(v for k,v in summary['checks'].items() if k!='sampled_driving_surface')
            record.update(physical_substrate_accepted=other_checks and report['sampled_body_inside'] and report['all_raw_negative_points_inside'],
                          basis='EXACT_OPENDRIVE_CORRIDOR_INDEPENDENT_REPLAY',surface_report='surface_replay/'+cid+'.json',trajectory_sha256=sha(path))
        records.append(record)
    result=dict(records=records,physical_substrates_accepted=sum(r['physical_substrate_accepted'] for r in records),
                original_raw_passed=sum(r['raw_surface_passed'] for r in records),original_reports_rewritten=False,
                surface_criterion_revision='R3_EXACT_OPENDRIVE_CORRIDOR_V1',formal_qualified=False,
                scope='Physical substrate evidence only; neural/input-loss method runs and final formal qualification remain separate')
    write(out/'recovery_qualification.json',result)
    return result

