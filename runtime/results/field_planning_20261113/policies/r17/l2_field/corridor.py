"""Perception-only proof that a held stationary vehicle lies outside the ego corridor."""
import numpy as np


def stationary_group(field,actor_id):
    fused=[t for t in field.tracks if t['source']=='fused' and t['id']==actor_id
           and t['label']==0 and t['confidence']>=.7]
    if len(fused)!=1:
        return []
    groups={}
    for track in field.tracks:
        if track['source'] in ('ego','rsu') and '+' in str(track.get('group','')):
            groups.setdefault(track.get('group'),[]).append(track)
    matching=[]
    for group in groups.values():
        if len(group)!=2 or {t['source'] for t in group}!={'ego','rsu'}:
            continue
        # The ego view can weaken beside a parked body while RSU and fused
        # detection remain reliable. Require positive support from BOTH views
        # and mean source reliability, without shrinking either risk envelope.
        confidence=[t['confidence'] for t in group]
        if min(confidence)<.5 or np.mean(confidence)<.7:
            continue
        if (min(t.get('hits',0) for t in group)<3 or
                min(t.get('age',0.) for t in group)>=.05 or max(t.get('age',0.) for t in group)>.45
                or np.linalg.norm(np.subtract(group[0]['xy'][0],group[1]['xy'][0]))>=.6):
            continue
        members=group+fused
        if any(t['label']!=0 or
               np.max(np.linalg.norm(np.diff(np.asarray(t['xy']),axis=0)/field.dt,axis=1))>=.3
               for t in members):
            continue
        center=np.mean([t['xy'][0] for t in group],axis=0)
        if np.linalg.norm(center-fused[0]['xy'][0])<.75:
            matching.append(members)
    return matching[0] if len(matching)==1 else []


def outside_route(group,reference,extent,padding=None):
    """Require every predicted box corner to stay on the same outside side.

    The public connected lane reference, not a short learned stopped path,
    defines the corridor. A front vehicle cannot qualify by being far away.
    """
    if not group:
        return dict(ok=False,reason='stationary_corroboration')
    line=np.asarray(reference,dtype=float)
    segments=np.diff(line,axis=0)
    lengths=np.linalg.norm(segments,axis=1)
    if len(line)<4 or np.min(lengths)<1e-4:
        return dict(ok=False,reason='reference')
    tangents=segments/lengths[:,None]
    angles=np.unwrap(np.arctan2(tangents[:,0],tangents[:,1]))
    if np.ptp(angles)>.2:
        return dict(ok=False,reason='curved_corridor')
    line=np.vstack((line[0]-6.*tangents[0],line))
    segments=np.diff(line,axis=0);lengths=np.linalg.norm(segments,axis=1)
    tangents=segments/lengths[:,None]
    normals=np.column_stack((tangents[:,1],-tangents[:,0]))
    margin=max(.45,max(t['sigma'][0] for t in group)) if padding is None else float(padding)
    signed_gaps=[]
    for track in group:
        length,width=track['extent'];yaw=track['yaw']
        forward=np.array([np.sin(yaw),np.cos(yaw)])
        right=np.array([np.cos(yaw),-np.sin(yaw)])
        corners=np.asarray(track['xy'])[:,None,:]+np.asarray([
            a*length*forward+b*width*right for a,b in ((-1,-1),(-1,1),(1,1),(1,-1))])[None,:,:]
        corners=corners.reshape(-1,2)
        relative=corners[:,None,:]-line[:-1]
        u=np.sum(relative*segments,axis=-1)/lengths**2
        clipped=np.clip(u,0.,1.)
        errors=np.linalg.norm(relative-clipped[:,:,None]*segments,axis=-1)
        closest=np.argmin(errors,axis=1)
        station_u=u[np.arange(len(corners)),closest]
        if np.any((closest==0)&(station_u<0.)) or np.any((closest==len(segments)-1)&(station_u>1.)):
            return dict(ok=False,reason='outside_reference_support')
        signed=np.sum(relative[np.arange(len(corners)),closest]*normals[closest],axis=1)
        ego_width=extent[1]*np.abs(tangents[closest,1])+extent[0]*np.abs(tangents[closest,0])
        signed_gaps.append((signed,ego_width+margin))
    left=min(float(np.min(-s-w)) for s,w in signed_gaps)
    right=min(float(np.min(s-w)) for s,w in signed_gaps)
    clearance=max(left,right)
    return dict(ok=clearance>.05,reason='corroborated_vehicle_outside_corridor',
                lateral_margin_m=clearance,uncertainty_margin_m=margin,
                side='right' if right>left else 'left',
                group=group[0].get('group'),sources=sorted(t['source'] for t in group))


def outside_candidate_corridor(group,reference,extent,shift):
    """Classify roadside geometry, then prove its padded candidate corridor.

    A small in-lane nudge can clear an uncertain roadside boundary even when
    the centerline's padded corridor cannot. A vehicle intruding into the
    nominal physical body corridor never qualifies for this hold recovery.
    Full actual path, road, execution bounds and timed checks remain separate.
    """
    nominal=outside_route(group,reference,extent,padding=0.)
    if not nominal['ok'] or abs(shift)>.85001:
        return dict(nominal,ok=False,reason='nominal_body_corridor_occupied')
    line=np.asarray(reference,dtype=float)
    tangent=np.gradient(line,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    normals=np.column_stack((tangent[:,1],-tangent[:,0]))
    proof=outside_route(group,line+float(shift)*normals,extent)
    proof.update(nominal_body_margin_m=nominal['lateral_margin_m'],reference_offset_m=float(shift))
    return proof


def spatial_check(field,candidate,manager,module):
    """Check the complete geometric path as well as the timed native checks."""
    points=module.sample_polyline(np.vstack(([0.,0.],candidate.path.points)),.35)
    headings=module.path_yaws(points)
    extent=manager._ego_extent()
    clearances=[]
    for pred in manager._physical_predictions:
        future=manager._prediction_positions(pred)
        if len(future)<2 or np.max(np.linalg.norm(np.diff(future,axis=0)/manager.prediction_dt,axis=1))>=.3:
            continue
        current,_=manager._current_position(pred,future,manager._current_ego_actor)
        size,yaw=manager._extent(pred)
        clearances.append(float(np.min(module.box_gap(current-points,headings,yaw,extent,size))))
    minimum=min(clearances) if clearances else -1.
    times=np.linspace(0.,len(candidate.waypoints)*manager.planner_dt,11)
    peak=float(np.max(field.query(points[None,:,0],points[None,:,1],times[:,None],
                                  headings[None,:],extent[0],extent[1])))
    return dict(ok=bool(minimum>=manager.admissible_clearance and peak<.95),
                full_static_clearance_m=minimum,full_potential_peak=peak)
