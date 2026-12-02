import argparse,os,subprocess,sys,traceback
from pathlib import Path
from artifact_io import read,write,sha,verify
from profile_core import build_runtime,select_jobs
from cost_analysis import analyse
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--origin-run',required=True);p.add_argument('--out',required=True);p.add_argument('--port',type=int,default=41000);p.add_argument('--execute',action='store_true');p.add_argument('--exclusive-world',action='store_true');a=p.parse_args()
    verify(HERE,read(HERE/'MANIFEST.sha256.json'));origin=Path(a.origin_run).resolve();root=Path(a.root).resolve();out=Path(a.out).resolve()
    verify(origin,read(HERE/'PARENT_BINDING.json')['origin_pins']);freeze=origin/'freeze';q=read(freeze/'MAIN_QUALIFICATION.json');verify(freeze,q['evidence_files'])
    jobs=[j for j in select_jobs(read(freeze/q['matrix_file'])['jobs']) if j['method']=='M2']
    if len(jobs)!=5:raise ValueError('Expected all five fixed diagnostic cells')
    if not(a.execute and a.exclusive_world):print('Plan only, five M2 diagnostic cells: '+str([j['job_id'] for j in jobs]));return
    out.mkdir(parents=True,exist_ok=False);runtime=build_runtime(freeze/'runtime',out/'diagnostic_runtime',HERE)
    sys.path.insert(0,str(runtime));from run_check import snapshot
    from world_session import Session
    from suite_io import files,archive
    write(out/'DIAGNOSTIC_PLAN.json',dict(jobs=jobs,scope='Function-cost diagnosis only; profiler overhead, not latency benchmark',
        scene_changed=False,controller_changed=False,thresholds_changed=False,formal_results_replaced=False))
    results=[];attempts=[];error=None
    try:
        initial=snapshot(root)
        with Session(a.port) as world:
            for job in jobs:
                world.idle();folder=out/job['job_id'];print('Cost diagnosis '+job['job_id'],flush=True)
                command=[sys.executable,str(runtime/'run_method_cell.py'),'--root',str(root),'--out',str(folder),'--site',str(freeze/job['case_file']),'--method','M2','--condition','C0','--m1-id','T0','--port',str(a.port)]
                att=dict(job_id=job['job_id'],sealed=False);attempts.append(att);write(out/'attempts.json',attempts)
                env={k:v for k,v in os.environ.items() if not k.startswith(('TRUSTRISK_','JUNE_'))};env.pop('LD_LIBRARY_PATH',None);env['PYTHONUNBUFFERED']='1'
                with (out/(job['job_id']+'.log')).open('x',encoding='utf8') as log:proc=subprocess.run(command,cwd=str(root),env=env,stdout=log,stderr=subprocess.STDOUT)
                att.update(sealed=True,returncode=proc.returncode,files=files(folder));write(out/'attempts.json',attempts)
                if proc.returncode:raise RuntimeError('Diagnostic cell failed; retained, no retry: '+job['job_id'])
                checks=read(folder/'runtime_checks.json')
                if not all(checks['checks'].values()) or checks['failed']:raise ValueError('Runtime checks failed')
                result=dict(job=job,costs=analyse(folder),endpoint=read(folder/'formal_endpoint.json'),completion=read(folder/'prescribed_completion.json'))
                results.append(result);write(out/'RESULTS.json',results);world.idle()
        if snapshot(root)!=initial:raise ValueError('Original source/model changed')
        verify(freeze,q['evidence_files'])
    except Exception as exc:error=repr(exc);(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        write(out/'SUMMARY.json',dict(scope='FIVE_FAMILY_M2_FUNCTION_COST_DIAGNOSIS',planned=5,attempted=len(attempts),completed=len(results),pending_unattempted=5-len(attempts),error=error,
            automatic_retries=0,latency_benchmark_replaced=False,controllers_optimized=False,formal_results_replaced=False))
        print(str(archive(out)),flush=True)
    if error:raise SystemExit(2)
if __name__=='__main__':main()
