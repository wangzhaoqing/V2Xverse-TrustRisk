"""Import all five completed cells, run only the five never started."""
import argparse
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from artifact_io import read, write, sha, verify
from timing_review import import_prior, analyse_cell, aggregate
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--origin-run',required=True);p.add_argument('--prior-run',required=True);p.add_argument('--out',required=True)
    p.add_argument('--port',type=int,default=41000);p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');a=p.parse_args()
    verify(HERE,read(HERE/'MANIFEST.sha256.json'));prior=Path(a.prior_run).resolve();origin=Path(a.origin_run).resolve();root=Path(a.root).resolve();out=Path(a.out).resolve()
    plan,records=import_prior(prior,HERE);verify(origin,read(HERE/'PARENT_BINDING.json')['origin_pins'])
    freeze=origin/'freeze';q=read(freeze/'MAIN_QUALIFICATION.json');verify(freeze,q['evidence_files'])
    matrix=read(freeze/q['matrix_file'])['jobs']
    from profile_core import select_jobs
    if select_jobs(matrix)!=plan['jobs']:raise ValueError('Frozen ten-cell plan differs')
    pending=plan['jobs'][5:]
    if not(a.execute and a.exclusive_world):print('Plan only:reuse5, run5 untouched cells: '+str([j['job_id'] for j in pending]));return
    out.mkdir(parents=True,exist_ok=False);runtime=out/'timing_runtime'
    shutil.copytree(prior/'timing_runtime',runtime,ignore=shutil.ignore_patterns('__pycache__'));verify(runtime,read(runtime/'MANIFEST.sha256.json'))
    # Preserve identical capture instrumentation and agent generation. Only the
    # outer offline phase-join and continuation bookkeeping are corrected.
    if sha(runtime/'MANIFEST.sha256.json')!=read(HERE/'PRIOR_PROFILE_PINS.json')['timing_runtime/MANIFEST.sha256.json']:raise ValueError('Capture runtime changed')
    write(out/'PROFILE_PLAN.json',plan);write(out/'IMPORTED_FIVE.json',records)
    write(out/'PRIOR_BINDING.json',dict(prior_path=str(prior),pins=read(HERE/'PRIOR_PROFILE_PINS.json'),raw_evidence_rewritten=False))
    sys.path.insert(0,str(runtime));from run_check import snapshot
    from world_session import Session
    from suite_io import files,archive
    attempts=[];error=None
    try:
        initial=snapshot(root)
        with Session(a.port) as world:
            for job in pending:
                world.idle();folder=out/job['job_id'];print('Timing remaining '+job['job_id'],flush=True)
                command=[sys.executable,str(runtime/'run_method_cell.py'),'--root',str(root),'--out',str(folder),'--site',str(freeze/job['case_file']),'--method',job['method'],'--condition','C0','--m1-id','T0','--port',str(a.port)]
                att=dict(job_id=job['job_id'],sealed=False);attempts.append(att);write(out/'attempts.json',attempts)
                env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                with (out/(job['job_id']+'.log')).open('x',encoding='utf8') as log:proc=subprocess.run(command,cwd=str(root),env=env,stdout=log,stderr=subprocess.STDOUT)
                att.update(sealed=True,returncode=proc.returncode,files=files(folder));write(out/'attempts.json',attempts)
                if proc.returncode:raise RuntimeError('Cell execution failed; no retry: '+job['job_id'])
                value=analyse_cell(folder,job);value['source']='NEW_PREVIOUSLY_UNSTARTED';records.append(value);write(out/'RESULTS.json',records);world.idle()
        if snapshot(root)!=initial:raise ValueError('Original source/model changed')
        verify(freeze,q['evidence_files']);verify(prior,read(HERE/'PRIOR_PROFILE_PINS.json'))
    except Exception as exc:error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        write(out/'RESULTS.json',records)
        write(out/'SUMMARY.json',dict(scope='TEN_CELL_DECISION_TIMING_ENGINEERING',planned=10,imported_cells=5,new_attempts=len(attempts),new_completed=len(records)-5,total_completed=len(records),
            pending_unattempted=5-len(attempts),error=error,aggregate=aggregate(records),automatic_retries=0,old_completed_cells_rerun=0,
            original_formal_outcomes_modified=False,original_raw_timing_modified=False,full_stack_latency_measured=False,
            phase_basis='Actual same-frame scene/control phases; fixed40-tick context is not the phase gate'))
        print(str(archive(out)),flush=True)
    if error:raise SystemExit(2)
if __name__=='__main__':main()
