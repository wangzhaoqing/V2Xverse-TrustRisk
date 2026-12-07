"""Drain one known failing trial and its video before starting its frozen fix."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source');parser.add_argument('destination')
    args=parser.parse_args()
    runtime=Path(__file__).resolve().parents[3]
    root=runtime/'results/decision_research_20261202'
    source=(root/args.source).resolve();destination=(root/args.destination).resolve()
    if source.parent!=root or destination.parent!=root:raise ValueError('Research folders only')
    marker=root/'CURRENT_WORK.json'
    limit=time.monotonic()+7200
    while time.monotonic()<limit:
        current=json.loads(marker.read_text())
        if ('PAUS' in current.get('status','').upper() or
                current.get('active_campaign')!=str(source) or current.get('next_campaign')!=str(destination)):
            print('Cancelled or superseded; no launch',flush=True);return
        status=subprocess.check_output(['systemctl','--user','show','v2xverse-unattended-all-types.service',
                                        '-p','ActiveState','--value']).decode().strip()
        if status in ('active','activating','deactivating'):
            time.sleep(10);continue
        job=json.loads((source/'plan.json').read_text())[0]
        trial=source/job['case']/'P26/attempt_1'
        if not (trial/'result.json').exists():raise RuntimeError('No terminal to diagnose')
        result=json.loads((trial/'result.json').read_text())
        if not result.get('native_records') or result.get('safe_complete_interaction'):
            raise RuntimeError('Unexpected outcome; requires new evidence review')
        from research_gate import verified_video
        if not verified_video(trial):raise RuntimeError('Full failure video missing; keep pending')
        import hashlib
        policy=destination/'policy'
        if json.loads((policy/'hashes.json').read_text())!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in policy.glob('*.py')}:
            raise RuntimeError('Next policy differs from frozen validation')
        completed=dict(candidate=source.name,case=job['case'],terminal=result['native_status'],
                       collisions=result['collision_count'],route_pct=result['route_pct'],
                       stopped_s=result['stopped_seconds'])
        current.update(active_campaign=str(destination),next_campaign=None,
            entry='scripts/run_all_interactions.sh --research '+str(destination.relative_to(runtime)),
            comparison=str(destination/'comparison.json'),status='STARTING_FROZEN_RESEARCH_FIX',
            last_native_result=completed,updated_at=datetime.datetime.now().astimezone().isoformat())
        temporary=marker.with_suffix('.advance.tmp')
        temporary.write_text(json.dumps(current,ensure_ascii=False,indent=2)+'\n');temporary.replace(marker)
        launch=subprocess.run(['bash',str(runtime/'scripts/run_all_interactions.sh'),'--research',str(destination)],cwd=str(runtime))
        receipt=dict(previous=completed,next=str(destination),returncode=launch.returncode,
                     at=datetime.datetime.now().astimezone().isoformat(),video_verified=True)
        (destination/'automatic_start.json').write_text(json.dumps(receipt,indent=2)+'\n')
        if launch.returncode:raise RuntimeError('Next native service did not launch')
        print('Started frozen fix after terminal and video',receipt,flush=True);return
    raise TimeoutError('Previous trial did not drain in two hours; no parallel launch')


if __name__=='__main__':main()
