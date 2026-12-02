import argparse
from pathlib import Path
from artifact_io import read, write, verify
from timing_review import import_prior, aggregate

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior-run',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    here=Path(__file__).resolve().parent;verify(here,read(here/'MANIFEST.sha256.json'))
    plan,records=import_prior(a.prior_run,here);out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    write(out/'RESULTS.json',records);write(out/'SUMMARY.json',dict(planned=10,imported=5,pending=5,new_carla_runs=0,original_raw_changed=False,aggregate=aggregate(records)))
    print('Five completed cells imported offline; five untouched cells pending. No CARLA/GPU run.')
if __name__=='__main__':main()
