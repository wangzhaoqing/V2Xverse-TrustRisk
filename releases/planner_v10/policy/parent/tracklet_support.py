"""Recover measured temporal support across detector ID/label fragmentation.

Association uses geometry at observation time, not scene IDs or simulator truth.
This is a CV data-association hypothesis, not an exhaustive physical guarantee.
Every matching old velocity and new measured displacement is retained. Distinct
plausible object locations remain unknown; labels never establish identity.
"""
import copy
from pathlib import Path
import shutil
import numpy as np

CONTRACT='capture_aligned_tracklet_support_v1'


def continue_tracklets(tracks, dt):
    from .motion_support import _contains_measured_center
    result=[]
    anchors=[t for t in tracks if t.get('source') in ('fused','ego','rsu') and t.get('hits',0)>=2
             and t.get('velocity_initialization_correction')]
    for track in tracks:
        if track.get('motion_support',{}).get('state')!='velocity_unobserved':
            result.append(track);continue
        center=np.asarray(track['xy'][0],float);age=float(track['age']);matches=[]
        for anchor in anchors:
            if anchor['source']==track['source'] and anchor['id']==track['id']:continue
            xy=np.asarray(anchor['xy'],float);velocity=(xy[-1]-xy[0])/((len(xy)-1)*dt)
            capture=xy[0]-age*velocity
            if (_contains_measured_center(track,center,capture)
                    and _contains_measured_center(anchor,capture,center)):
                # Use temporal support only at finite delivered observation ages.
                gap=float(anchor['age'])-age
                hypotheses=[('observed_cv_history',velocity)]
                if gap>=dt-1e-6:
                    measured=(center-(xy[0]-float(anchor['age'])*velocity))/gap
                    if not np.isfinite(measured).all() or np.linalg.norm(measured)>35.:
                        continue
                    hypotheses.append(('new_capture_displacement',measured))
                matches.append((anchor,velocity,capture,gap,hypotheses))
        consistent=bool(matches) and all(
            _contains_measured_center(a,pa,pb) and _contains_measured_center(b,pb,pa)
            for a,va,pa,ga,ha in matches for b,vb,pb,gb,hb in matches)
        if not consistent:
            result.append(track);continue
        for anchor,prior,capture,gap,hypotheses in matches:
            for kind,velocity in hypotheses:
                out=copy.deepcopy(track);out.pop('extent_knots',None)
                out['xy']=(center+(age+np.arange(len(track['xy']))*dt)[:,None]*velocity).tolist()
                out['motion_support']=dict(contract=CONTRACT,state='capture_aligned_tracklet_velocity',
                    observed_hits=track['hits'],anchor_source=anchor['source'],anchor_id=anchor['id'],
                    anchor_hits=anchor['hits'],anchor_age_s=anchor['age'],anchor_label=anchor['label'],
                    measurement_age_s=age,capture_time_gap_s=gap,
                    new_measured_center=center.tolist(),anchor_measured_center=(np.asarray(anchor['xy'][0])-anchor['age']*prior).tolist(),
                    capture_center_residual_m=float(np.linalg.norm(center-capture)),
                    association='mutual_capture_time_footprints_and_consistent_all_matches',
                    velocity_kind=kind,velocity_mps=velocity.tolist(),matched_tracklets=len(matches),
                    assumption='CV history links fragmented measured boxes; all consistent velocity hypotheses retained, not proven object identity')
                result.append(out)
    return result


def stage(folder):
    package=Path(folder)/'l2_field';p=package/'field.py';text=p.read_text()
    old='return OccupancyField(prepare_tracks(tracks, dt), dt)'
    if text.count(old)!=1:raise ValueError('Unknown motion-support assembly')
    text=text.replace(old,'from .tracklet_support import continue_tracklets\n    return OccupancyField(continue_tracklets(prepare_tracks(tracks, dt), dt), dt)')
    compile(text,str(p),'exec');shutil.copyfile(str(Path(__file__)),str(package/'tracklet_support.py'));p.write_text(text)
