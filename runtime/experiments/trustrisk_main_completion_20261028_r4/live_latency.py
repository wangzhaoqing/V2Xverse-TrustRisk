"""Run one current live reference, then independently review its controlled epoch."""
import argparse,subprocess,sys
from pathlib import Path
from suite_io import read,write
from latency_review import assess

def main():
 p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--site',required=True);p.add_argument('--baseline',action='store_true');p.add_argument('--port',type=int,default=41000);a=p.parse_args()
 out=Path(a.out);stage=out/'cell'
 proc=subprocess.run([sys.executable,str(Path(a.runtime)/'run_input_cell.py'),'--root',a.root,'--out',str(stage),'--site',a.site,'--method','B_PHY','--condition','C0','--port',str(a.port),'--m1-id','T0'])
 report=assess(stage,read(a.site),proc.returncode,require_delay=not a.baseline);write(out/'report.json',report)
 if not report['execution_complete']:raise SystemExit(2)
if __name__=='__main__':main()
