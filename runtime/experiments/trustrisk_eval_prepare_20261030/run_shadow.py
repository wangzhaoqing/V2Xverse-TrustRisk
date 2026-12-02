"""Validate provider messages offline; no real model or controller is loaded."""
import argparse,json
from pathlib import Path
from artifact_io import read,rows,write,sha,verify
from prediction_contract import prepare_shadow
def main():
    p=argparse.ArgumentParser();p.add_argument('--requests',required=True);p.add_argument('--out',required=True);a=p.parse_args();here=Path(__file__).resolve().parent
    verify(here,read(here/'MANIFEST.sha256.json'));source=Path(a.requests).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    results=[]
    for i,r in enumerate(rows(source)):
        try:
            result=prepare_shadow(r['packet'],r['use_time'],r['ego_pose'],r.get('consumer_dt',.2),r.get('consumer_steps',10),r['use_clock_id'])
            results.append(dict(request_index=i,contract_valid=True,result=result))
        except Exception as exc:results.append(dict(request_index=i,contract_valid=False,error=repr(exc),controls_written=False,runtime_installed=False))
    write(out/'SHADOW_RESULTS.json',results);write(out/'SUMMARY.json',dict(requests=len(results),contract_valid=sum(r['contract_valid'] for r in results),
        request_file_sha256=sha(source),scope='Offline interface validation, not model inference or closed-loop equivalence',carla_runs=0,gpu_runs=0,controls_written=False,runtime_installed=False))
    print(str(out/'SUMMARY.json'))
if __name__=='__main__':main()
