"""Share observed physical motion across sensor births and class jitter.

A new source-local identifier is not necessarily a new physical actor. Only
strong measured-box overlap associates it with an already observed motion.
The measured body is retained; unmatched births keep the unknown-speed prior.
"""
import numpy as np

from team_code.trustrisk.tracker import _polygon_overlap


def polygon(track):
    forward = np.asarray([np.sin(track['yaw']),np.cos(track['yaw'])])
    right = np.asarray([forward[1],-forward[0]])
    length,width = track['extent']
    center = np.asarray(track['xy'][0])
    return center+np.asarray([length*forward+width*right,
        length*forward-width*right,-length*forward-width*right,-length*forward+width*right])


def share(tracks,dt,manager):
    associations = getattr(manager,'_round_motion_associations',{}) if manager is not None else {}
    confirmed = { (t['source'],t['id']):t for t in tracks
        if t['source']!='low_lidar' and t.get('hits',0)>=2
        and t.get('predictor') in ('perception_cv','single_source_cv') }
    result = []
    for original in tracks:
        key = (original['source'],original['id'])
        if original['source']=='low_lidar' or original.get('label')!=0 or original.get('hits',0)>1:
            result.append(original)
            continue
        match = associations.get(key)
        donor = confirmed.get(match['key']) if match is not None else None
        if donor is None:
            options = []
            for donor_key,candidate in confirmed.items():
                distance = float(np.linalg.norm(np.asarray(candidate['xy'][0])-original['xy'][0]))
                if distance > (
                        np.linalg.norm(candidate['extent'])+np.linalg.norm(original['extent'])):
                    continue
                iou,iom = _polygon_overlap(polygon(original),polygon(candidate))
                # Use the tracker's existing overlap/cross-label association
                # scales, including a partially observed same-class body.
                same_body = (iou>=.55 or (candidate['label']==original['label'] and iom>=.55)
                    or (distance<=.70 and (iou>=.15 or iom>=.50)))
                if same_body:
                    options.append((iou,int(candidate['hits']),donor_key,candidate))
            if options:
                iou,_,donor_key,donor = max(options,key=lambda value:value[:2])
                match = dict(key=donor_key,initial_iou=float(iou))
                associations[key] = match
        if donor is None:
            result.append(original)
            continue
        track = dict(original)
        xy = np.asarray(donor['xy'])
        velocity = (xy[-1]-xy[0])/((len(xy)-1)*dt)
        age = float(original.get('age',0.))
        times = age+np.arange(len(original['xy']))*dt
        track['xy'] = (np.asarray(original['xy'][0])+times[:,None]*velocity).tolist()
        track['hits'] = int(donor['hits'])
        track['velocity_momentum'] = float(donor['velocity_momentum'])
        track['predictor'] = 'single_source_cv'
        track['motion_corroboration'] = dict(source=donor['source'],id=donor['id'],
            observed_hits=int(donor['hits']),initial_iou=match['initial_iou'],
            source_identifier_is_not_physical_birth=True,measured_body_retained=True)
        result.append(track)
    if manager is not None:
        live = {(t['source'],t['id']) for t in tracks}
        manager._round_motion_associations = {k:v for k,v in associations.items() if k in live}
    return result
