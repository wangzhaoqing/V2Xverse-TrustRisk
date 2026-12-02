"""Continue unfinished junction validations after the current service exits."""
from pathlib import Path
import subprocess
import sys
import time


while subprocess.run(['systemctl','--user','is-active','--quiet',
                      'v2xverse-diversity-junction-retry-20261128.service']).returncode == 0:
    time.sleep(10)
subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('run_native.py')),'--retry-junctions'],
               check=True)
