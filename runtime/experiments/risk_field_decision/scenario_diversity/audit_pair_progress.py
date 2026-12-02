"""Incremental video/coverage checks, separate from the native test queue."""
import json
from pathlib import Path
import time
import os

from run_pairs import OUT,save
OUT=Path(os.environ.get('DIVERSITY_CAMPAIGN_ROOT',str(OUT)))


def audit():
    plan=json.loads((OUT/'plan.json').read_text())
    cells=[]
    for job in plan:
        identities={}
        for method in ('M2','P26'):
            folder=OUT/job['case']/method/'attempt_1'
            result=folder/'result.json'
            if not result.exists():continue
            row=json.loads(result.read_text())
            identity=json.loads((folder/'pair_identity.json').read_text()) if (folder/'pair_identity.json').exists() else {}
            identities[method]=identity
            # This screening flag is intentionally conservative. Full class
            # coverage and strong interactions are different reported measures.
            distance=row.get('minimum_actor_center_distance_m')
            row['close_interaction_screen']=distance is not None and distance<10.
            row['l2_or_l3_observed']=any(row.get('levels',{}).get(k,0)>0 for k in ('2','3'))
            field_path=folder/'field_frames.jsonl'
            built=0; selected=0
            if field_path.exists():
                with field_path.open() as stream:
                    for line in stream:
                        item=json.loads(line)
                        built+=int(item.get('field_built',False))
                        selected+=int(item.get('gate')=='selected')
            row['riskfield_built_decisions']=built
            row['riskfield_selected_decisions']=selected
            receipt=folder/'video_receipt.json'
            video=folder/(method+'_CARLA和BEV.mp4')
            qc=folder/'video_quality.json'
            if receipt.exists() and video.exists() and not qc.exists():
                import cv2
                cap=cv2.VideoCapture(str(video));black=[];white=[];count=0
                while True:
                    ok,image=cap.read()
                    if not ok:break
                    image=image[:,:960]
                    if float((image.max(axis=2)<12).mean())>.95:black.append(count)
                    if float((image.min(axis=2)>245).mean())>.95:white.append(count)
                    count+=1
                cap.release()
                native=json.loads(receipt.read_text())
                save(qc,dict(decoded_frames=count,expected_frames=native['frames'],black_frames=black,white_frames=white,
                    passed=count==native['frames'] and count>0 and not black and not white and native.get('error') is None))
            row['video_quality']=json.loads(qc.read_text()) if qc.exists() else None
            cells.append(row)
        if len(identities)==2:
            keys=('route_sha256','scenario_sha256','parameters_sha256','navigation_sha256','rsu','condition','seed')
            mismatches=[key for key in keys if identities['M2'].get(key)!=identities['P26'].get(key)]
            save(OUT/job['case']/'pair_check.json',dict(accepted=not mismatches,mismatches=mismatches,checked_keys=keys))
    save(OUT/'coverage_audit.json',dict(planned_interaction_types=len(plan),planned_trials=2*len(plan),
        measured_trials=len(cells),close_interaction_trials=sum(row['close_interaction_screen'] for row in cells),
        l2_or_l3_trials=sum(row['l2_or_l3_observed'] for row in cells),
        field_selected_trials=sum(row['riskfield_selected_decisions']>0 for row in cells),cells=cells,
        note='Distance screening is based on actor centers, not certified body clearance; unresolved weak interaction cases remain in the denominator'))
    current=OUT/'state.json'
    if current.exists():
        save(OUT.parent/'state.json',dict(json.loads(current.read_text()),
            campaign='ALL_TYPES_PAIRED',report_path=str(OUT/'report.json')))


if __name__=='__main__':
    while True:
        try:audit()
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(20)
