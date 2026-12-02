"""Repair only the new paired campaign's finalized incomplete videos."""
import json
from pathlib import Path
import subprocess
import sys
import time
import os
import signal

from run_pairs import OUT,HERE,save

retry={}
while True:
    jobs=[]
    original_state=OUT/'state.json'
    retired=original_state.exists() and json.loads(original_state.read_text()).get('stage')=='SUPERSEDED_PARTIAL_PROTOCOL'
    roots=[] if retired else [OUT]
    roots+=[OUT.parent/'complete_interaction']
    roots+=[OUT.parent/'level_persistence_20261128']
    roots+=[OUT.parent/'follow_route_retest', OUT.parent/'fixture_regression_v3', OUT.parent/'obstacle_follow_retest']
    roots+=[p for p in (OUT.parent/'flow_pilot').glob('*') if not (p/'superseded.json').exists()]
    seen=set()
    for path in (path for root in roots for path in root.glob('*/*/attempt_1/result.json')):
        folder=path.parent.resolve()
        if folder in seen:continue
        seen.add(folder)
        receipt=folder/'video_receipt.json'
        if not receipt.exists():continue
        row=json.loads(receipt.read_text())
        if (row.get('error') or row.get('black_frames') or row.get('white_frames') or
                row.get('presentation_quality')!='HIGH_720P_V1' or not row.get('coverage_verified')):
            if time.monotonic()>=retry.get(folder,0):jobs.append(folder)
    available=next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    if jobs and available>=6*1024*1024:
        folder=sorted(jobs,key=lambda p:not json.loads((p/'video_receipt.json').read_text()).get('error'))[0]
        unit='v2xverse-trial-video-replay'
        subprocess.run(['systemctl','--user','restart','--no-block',unit],check=True)
        restarted=time.monotonic();forced=False
        while time.monotonic()-restarted<35:
            state=subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','--value']).decode().strip()
            if state=='active':break
            if state=='deactivating' and time.monotonic()-restarted>5 and not forced:
                subprocess.run(['systemctl','--user','kill','--signal=SIGKILL',unit],check=True);forced=True
            time.sleep(1)

        attempt=int(time.time())
        log=folder/('video_repair_'+str(attempt)+'.log')
        with log.open('w') as stream:
            process=subprocess.Popen([sys.executable,'-u',str(HERE/'repair_native_video.py'),str(folder)],
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code=process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
                code=124
                stream.write('High-quality replay exceeded 900 seconds\n')
        save(folder/('video_repair_'+str(attempt)+'.json'),dict(returncode=code,log=str(log),replay_port=41880,
            source='native recorder and exact frame-indexed decision telemetry'))
        print('Video repair',folder,code,flush=True)
        retry[folder]=time.monotonic()+120
    time.sleep(20)
