"""Recover an already-running child, then continue without a terminal lifetime."""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
cell=HERE/'trials/r20a/GHO_Q09/C0/run'
started=time.monotonic()
while not (cell/'field_audit.json').is_file():
    if time.monotonic()-started>2700:
        raise RuntimeError('Existing native run did not finish; preserve for diagnosis')
    time.sleep(5)
if not (cell.parent/'comparison.json').exists():
    subprocess.check_call([sys.executable,'-u',str(HERE/'run_trial.py'),'r20a','GHO_Q09','C0','--collect-only'])
subprocess.check_call([sys.executable,'-u',str(HERE/'continue_regressions.py')])
