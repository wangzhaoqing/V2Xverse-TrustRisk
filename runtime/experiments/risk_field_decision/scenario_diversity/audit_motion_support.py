"""Audit recorded forecast transformations, not underlying perception accuracy."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np


def contains(track, center, point):
    yaw=float(track['yaw']);d=np.asarray(point)-center
    return (abs(np.dot(d,[np.sin(yaw),np.cos(yaw)]))<=track['extent'][0]+1e-6
        and abs(np.dot(d,[np.cos(yaw),-np.sin(yaw)]))<=track['extent'][1]+1e-6)


def check_frame(frame):
    errors=[];counts=Counter();tracks=frame.get('tracks',[]);dt=frame.get('dt')
    if not tracks:return counts,errors
    def require(ok,reason,track):
        if not ok:errors.append(dict(step=frame.get('step'),source=track.get('source'),id=track.get('id'),reason=reason))
    for t in tracks:
        if t.get('source')=='low_lidar':continue
        try:
            xy=np.asarray(t['xy'],float);hits=t['hits'];age=float(t['age']);m=float(t['velocity_momentum'])
            assert isinstance(hits,int) and not isinstance(hits,bool) and hits>0
            assert np.isfinite(xy).all() and len(xy)>1 and dt>0 and age>=0 and 0<=m<1
            support=t.get('motion_support',{});correction=t.get('velocity_initialization_correction',{})
            if hits>=2:
                counts['initialized_cv']+=1
                factor=1-m**(hits-1)
                require(correction.get('observed_hits')==hits,'correction_hit_count',t)
                require(correction.get('momentum')==m,'correction_momentum',t)
                require(abs(correction.get('normalization',-1)-factor)<1e-10,'correction_factor',t)
                original=np.asarray(correction['original_velocity']);velocity=np.asarray(correction['corrected_velocity'])
                require(np.allclose(velocity,original/factor,atol=1e-6,rtol=1e-6),'normalization_velocity',t)
                require(np.allclose(xy,xy[0]+np.arange(len(xy))[:,None]*dt*velocity,atol=1e-4,rtol=1e-5),'corrected_knots',t)
            elif support.get('state')=='velocity_unobserved':
                counts['unknown_velocity']+=1
                require(support.get('speed_bound_mps')==35.,'unknown_speed_model',t)
                expected=np.asarray(t['extent'])+35.*(age+np.arange(len(xy))*dt)[:,None]
                require(np.allclose(t.get('extent_knots',[]),expected,atol=1e-6,rtol=1e-6),'unknown_reachability_bounds',t)
                require(np.allclose(xy,xy[:1],atol=1e-6),'unknown_center_motion',t)
            elif support.get('state') in ('independent_observed_velocity','capture_aligned_tracklet_velocity'):
                tracklet=support['state']=='capture_aligned_tracklet_velocity'
                counts['tracklet_velocity' if tracklet else 'independent_velocity']+=1
                anchors=[a for a in tracks if a.get('source')==support.get('anchor_source') and a.get('id')==support.get('anchor_id')]
                require(len(anchors)==1,'unique_recorded_anchor',t)
                if len(anchors)!=1:continue
                a=anchors[0];velocity=np.asarray(support['velocity_mps']);axy=np.asarray(a['xy'])
                if tracklet:
                    require(a['source'] in ('fused','ego','rsu') and a['hits']>=2,'observed_tracklet_history',t)
                    require((a['source'],a['id'])!=(t['source'],t['id']),'no_self_association',t)
                else:
                    require(a['source'] in ('ego','rsu') and a['source']!=t['source'],'independent_source',t)
                    require(a['hits']>=3 and a['age']<=dt+1e-6,'fresh_temporal_support',t)
                require(a['hits']==support['anchor_hits'] and a['age']==support['anchor_age_s'],'anchor_receipt',t)
                prior=(axy[-1]-axy[0])/((len(axy)-1)*dt)
                center=xy[0]-age*velocity;capture=axy[0]-age*prior
                if tracklet:
                    measured_anchor=axy[0]-a['age']*prior;gap=a['age']-age
                    require(abs(support['capture_time_gap_s']-gap)<1e-8,'tracklet_clock',t)
                    require(np.allclose(center,support['new_measured_center'],atol=1e-6),'new_capture_position',t)
                    require(np.allclose(measured_anchor,support['anchor_measured_center'],atol=1e-6),'old_capture_position',t)
                    kind=support['velocity_kind'];require(kind in ('observed_cv_history','new_capture_displacement'),'velocity_kind',t)
                    if kind=='new_capture_displacement':
                        require(gap>=dt-1e-6,'temporal_displacement_interval',t)
                        expected=(center-measured_anchor)/gap if gap>0 else np.array([np.nan,np.nan])
                        require(np.allclose(expected,velocity,atol=1e-6,rtol=1e-6),'measured_displacement_velocity',t)
                    else:require(np.allclose(prior,velocity,atol=1e-6,rtol=1e-6),'anchor_velocity',t)
                else:require(np.allclose(prior,velocity,atol=1e-6,rtol=1e-6),'anchor_velocity',t)
                require(contains(t,center,capture) and contains(a,capture,center),'capture_footprint_match',t)
                require(np.allclose(xy,center+(age+np.arange(len(xy))*dt)[:,None]*velocity,atol=1e-5,rtol=1e-5),'borrowed_knots',t)
            else:
                require(False,'one_hit_without_motion_support',t)
        except (KeyError,TypeError,ValueError,AssertionError,IndexError) as e:
            errors.append(dict(step=frame.get('step'),source=t.get('source'),id=t.get('id'),reason='invalid_motion_evidence',detail=str(e)))
    return counts,errors


def audit(folder):
    folder=Path(folder);p=folder/'field_frames.jsonl';counts=Counter();errors=[];n=0;last=None;partial=False;digest=hashlib.sha256()
    if p.exists():
        with p.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):partial=True;break
                frame=json.loads(line);digest.update(line)
                c,e=check_frame(frame);counts.update(c);errors.extend(e);n+=1;last=frame.get('step')
    source=folder/'l2_field/motion_support.py'
    return dict(frames=n,through_step=last,track_observations=dict(counts),violations=errors,
        partial_tail_omitted=partial,field_prefix_sha256=digest.hexdigest(),
        motion_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
        scope='Recorded transformation and cross-view association consistency only. Does not prove raw detector identity, perception correctness, all-direction physical speed bounds, collision avoidance, or native completion.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder');parser.add_argument('--output',required=True);args=parser.parse_args()
    result=audit(args.folder);Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('violations','scope')},indent=2));print('violations',len(result['violations']))
    raise SystemExit(bool(result['violations']))
