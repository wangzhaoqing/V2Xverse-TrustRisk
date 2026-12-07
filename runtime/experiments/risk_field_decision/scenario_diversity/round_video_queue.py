"""One HQ replay lane alongside the parallel LiDAR native evaluation lanes."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from round_runner import read, save, digest, now, methods, planned_folder, ROOT, HERE, CATALOG, write_units, gpu_fault
from run_pairs import reset_project_server


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('campaign',type=Path)
    args = parser.parse_args(); campaign = args.campaign.resolve()
    guard = (CATALOG/'round_replay.lock').open('w')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    unit = write_units([41880])[0]
    os.environ.update(V2X_ROUND_SERVER_UNIT=unit,V2X_ROUND_PORT='41880',
                      SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy')
    failures = {}
    while True:
        manifest = read(CATALOG/'manifest.json',{'entries':{}})
        pending, complete = [], 0
        for job in read(campaign/'plan.json'):
            for method in methods(campaign):
                folder = planned_folder(campaign,job['case'],method)
                result = read(folder/'result.json')
                if not result:
                    continue
                quality = read(folder/'video_quality.json',{})
                if quality.get('ok'):
                    complete += 1; continue
                if str(folder) in failures or not result.get('native_records'):
                    continue
                pending.append((folder,method))
        state = read(campaign/'state.json',{})
        if not pending:
            save(campaign/'video_pipeline_state.json',dict(stage='WAITING_NATIVE',complete=complete,
                failed=failures,updated_at=now()))
            if state.get('stage') in ('ROUND_FINISHED','CRITICAL_STOPPED','PAUSED','GPU_FAULT_STOPPED'):
                save(campaign/'video_pipeline_state.json',dict(stage='PIPELINE_FINISHED',
                    complete=complete,failed=failures,updated_at=now()))
                return
            time.sleep(5); continue
        folder,method = min(pending,key=lambda item:(item[0]/'result.json').stat().st_mtime)
        faults = gpu_fault()
        if faults:
            save(campaign/'video_pipeline_state.json',dict(stage='GPU_FAULT_STOPPED',
                evidence=faults,complete=complete,failed=failures,updated_at=now()))
            return
        save(campaign/'video_pipeline_state.json',dict(stage='RENDERING_HIGH720P',folder=str(folder),
            complete=complete,failed=failures,updated_at=now()))
        try:
            reset_project_server(41880)
            with (folder/'hq_pipeline.log').open('a') as output:
                subprocess.run([sys.executable,'-u',str(HERE/'repair_native_video.py'),str(folder)],
                    env=os.environ.copy(),stdout=output,stderr=subprocess.STDOUT,check=True,timeout=1800)
            quality = read(folder/'video_quality.json')
            receipt = read(folder/'video_receipt.json')
            ok = bool(quality.get('passed') and quality.get('coverage_verified') and
                      not receipt.get('black_frames') and not receipt.get('white_frames'))
            quality.update(ok=ok,round=campaign.name,checked_at=now(),
                           renderer='native recorder High720P + exact original-frame BEV',
                           sha256=digest(folder/(method+'_CARLA和BEV.mp4')))
            save(folder/'video_quality.json',quality)
        except Exception as error:
            failures[str(folder)]=dict(error=repr(error),at=now())
            save(folder/'video_pipeline_failure.json',failures[str(folder)])
        finally:
            subprocess.run(['systemctl','--user','stop',unit])


if __name__ == '__main__':
    main()
