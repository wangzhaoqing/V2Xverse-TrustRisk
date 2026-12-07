"""One-shot serial CPU repair of the audited canonical video catalogue."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'results/decision_research_20261202/video_presence_repair'


def save(value):
    p = OUT/'batch_state.json'; temporary = p.with_suffix('.tmp')
    value['at'] = datetime.datetime.now().astimezone().isoformat()
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = json.loads((ROOT/'results/decision_research_20261202/observation_coverage/video_underground_actor_audit.json').read_text())
        keys = [r['key'] for r in audit['rows'] if r.get('hidden_xy_verified_actor_frames',0)>0]
        finished, failed = [], []
        for key in keys:
            evidence = OUT/(key.replace('/','_')+'.json')
            if evidence.exists():
                r = json.loads(evidence.read_text())
                if r.get('status') == 'REPAIRED_AND_CAMERA_PIXEL_IDENTICAL':
                    from video_catalog import MANIFEST, digest
                    current = json.loads(MANIFEST.read_text())['entries'][key]
                    if digest(Path(current['video'])) == r['video_sha256']:
                        finished.append(key); continue
            while True:
                state = subprocess.check_output(['systemctl','--user','show',
                    'v2xverse-unattended-all-types','-p','ActiveState','--value']).decode().strip()
                if state not in ('active','activating','reloading'): break
                save(dict(stage='WAITING_FOR_NATIVE_QUEUE', current=key, planned=len(keys),
                          completed=finished, failed=failed))
                time.sleep(15)
            save(dict(stage='REPAIRING', current=key, planned=len(keys), completed=finished, failed=failed))
            with (OUT/(key.replace('/','_')+'.log')).open('a') as log:
                process = subprocess.run([sys.executable,'-u',str(HERE/'repair_bev_presence.py'),
                    '--key',key,'--evidence-dir',str(OUT)],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
            if process.returncode == 0:
                finished.append(key)
            else:
                failed.append(dict(key=key,returncode=process.returncode,
                                   original_video_retained=True))
        save(dict(stage='COMPLETE' if not failed else 'PARTIAL_REPAIR_REQUIRES_DIAGNOSIS',
                  planned=len(keys), completed=finished, failed=failed,
                  no_algorithm_result_changed=True, no_new_scene_results=True))
        return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
