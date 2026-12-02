"""Run the HUD validation without exhausting native evaluation memory."""
from pathlib import Path
import subprocess
import sys
import time

while True:
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    if available >= 10*1024*1024:
        break
    print('HUD native check waiting for 10 GiB available RAM',flush=True)
    time.sleep(20)
raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).with_name('run_native.py')),'--hud-check']))
