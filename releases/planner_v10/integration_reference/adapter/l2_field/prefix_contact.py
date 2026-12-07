"""Continuous contact of the declared first held-command bank hull.

No simulator, map, actor access is performed. Continuity is proved only for the declared piecewise-linear actor centres and unwrapped
linear body yaw, including bank-hull mixtures. It is not a dynamics or
continuous-parameter-domain guarantee for the real vehicle.
"""
import hashlib
import json
import math

import numpy as np


from team_code.trustrisk.physical_geometry import box_gap
from .contact import _support_max, _track

CONTRACT='held_command_bank_hull_continuous_contact_v1'
HOLD_S=.2
MAX_NODE_DT_S=.005
MIN_INTERVAL_S=.0003125
CONTACT_EPS_M=.001
MAX_INTERVALS_PER_TRACK=4096
RESIDUAL_ENVELOPE=dict(maximum_offset_m=.04,growth='linear_from_zero_over_hold',
    hold_s=.2,axes='actor_origin_local_right_forward')


def _plain(value):
    if isinstance(value,dict):return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value


def _hash(value):
    return hashlib.sha256(json.dumps(_plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _require(value,message):
    if not value:raise ValueError(message)


def _at(values,times,query):
    return np.column_stack([np.interp(query,times,values[:,axis]) for axis in range(values.shape[1])])


def _bank(prefixes):
    _require(prefixes.get('residual_envelope')==RESIDUAL_ENVELOPE,
             'missing or altered fixed first-hold residual envelope')
    branches=prefixes['branches']
    _require(isinstance(branches,list) and branches,'no explicit prefix branches')
    reference=None;models=[]
    for index,branch in enumerate(branches):
        times=np.asarray(branch['times_s'],dtype=float);poses=np.asarray(branch['local_poses'],dtype=float)
        _require(times.ndim==1 and len(times)>=2 and poses.shape==(len(times),3)
            and np.isfinite(times).all() and np.isfinite(poses).all()
            and abs(times[0])<1e-12 and abs(times[-1]-HOLD_S)<1e-12
            and np.min(np.diff(times))>0. and np.max(np.diff(times))<=MAX_NODE_DT_S+1e-12
            and np.array_equal(poses[0],np.zeros(3)),'invalid actor-centre/body-yaw prefix clock or origin')
        _require(np.max(np.abs(np.diff(poses[:,2])))<=math.pi,'prefix body yaw is not continuously unwrapped')
        if reference is None:reference=times.copy()
        else:_require(np.array_equal(reference,times),'branches use different held-control clocks')
        models.append(poses)
    return reference,np.asarray(models,dtype=float)


def _gap(bank,times,target,extent,start,end):
    # All internal actor knots are necessary: an endpoint-only chord could
    # miss an excursion or a turning body inside a broader interval.
    sample_times=np.r_[start,times[(times>start)&(times<end)],end]
    sampled=np.vstack([_at(branch,times,sample_times) for branch in bank])
    target_times=np.r_[start,target['knots'][(target['knots']>start)&(target['knots']<end)],end]
    target_points=_at(target['xy'],target['knots'],target_times)
    target_mid=.5*(target_points[0]+target_points[-1])
    target_motion_radius=float(np.max(np.linalg.norm(target_points-target_mid,axis=1)))
    lower=float(np.min(sampled[:,2]));upper=float(np.max(sampled[:,2]));heading=.5*(lower+upper)
    forward=np.array([math.sin(heading),math.cos(heading)])
    right=np.array([math.cos(heading),-math.sin(heading)])
    positions=sampled[:,:2]-target_mid
    longitudinal=positions.dot(forward);lateral=positions.dot(right)
    lo=np.array([longitudinal.min(),lateral.min()]);hi=np.array([longitudinal.max(),lateral.max()])
    midpoint=.5*(lo+hi);center=midpoint[0]*forward+midpoint[1]*right
    length=_support_max(extent[0],extent[1],lower-heading,upper-heading)
    width=_support_max(extent[1],extent[0],lower-heading,upper-heading)
    # The residual square is in the fixed decision-frame right/forward
    # coordinates, not in the rotating box coordinates. Its exact support
    # on either of our perpendicular SAT axes is e(|sin|+|cos|).
    residual=.04*end/HOLD_S*(abs(math.sin(heading))+abs(math.cos(heading)))
    enclosing=.5*(hi-lo)+np.array([length,width])+target_motion_radius+residual
    gap=float(box_gap(-center,heading,target['yaw'],enclosing,target['size']))
    _require(math.isfinite(gap),'nonfinite prefix SAT lower bound')
    return gap


def certify_prefix_contact(field,prefixes,full_tracking_extent):
    """Check every supplied hypothesis against the entire bank-hull model.

    A whole-hold broad phase may certify separation. If it cannot, every
    base interval is checked and adaptively split. A failed hull enclosure
    never falls back to clearing its individual branches: mixed bank states
    remain part of this declared engineering model.
    """
    proof=dict(contract=CONTRACT,ok=False,reason='unvalidated',horizon_s=HOLD_S,
        maximum_node_dt_s=MAX_NODE_DT_S,minimum_interval_s=MIN_INTERVAL_S,
        contact_epsilon_m=CONTACT_EPS_M,interval_budget_per_track=MAX_INTERVALS_PER_TRACK,
        model='piecewise_linear_actor_centres_and_unwrapped_linear_body_yaw_bank_hull',
        all_bank_mixtures_enclosed=True,parameter_domain_guarantee=False,dynamics_guarantee=False,
        road_continuity_claim=False,sigma_used_for_hard_contact=False,
        hypotheses=[],hypotheses_provided=len(field.tracks),hypotheses_checked=0,
        all_provided_hypotheses_checked=False,intervals_checked=0,subdivisions=0,
        source_prefixes_independently_regenerated=False)
    try:
        extent=np.asarray(full_tracking_extent,dtype=float)
        _require(extent.shape==(2,) and np.isfinite(extent).all() and np.min(extent)>0.,
                 'finite full tracking extent required')
        times,bank=_bank(prefixes)
        field_dt=float(field.dt)
        _require(math.isfinite(field_dt) and field_dt>0.,'invalid original field clock')
        proof.update(branches=len(bank),tracking_extent=extent.tolist(),prefixes_sha256=_hash(prefixes),
            residual_envelope=dict(RESIDUAL_ENVELOPE),
            original_field_sha256=_hash(field.tracks),field_dt_s=field_dt,
            original_field_sources=[dict(index=i,source=t['source'],id=_plain(t.get('id'))) for i,t in enumerate(field.tracks)])
        targets=[_track(track,field_dt) for track in field.tracks]
        failure=False
        for index,target in enumerate(targets):
            result=dict(index=index,source=target['source'],id=target['id'],ok=None,
                intervals_checked=0,subdivisions=0,whole_hold_broadphase=False,
                minimum_certified_gap_lower_bound_m=None)
            if failure:
                result['reason']='not_evaluated_after_prior_failure';proof['hypotheses'].append(result);continue
            minimum=math.inf
            def evaluate(start,end):
                if result['intervals_checked']>=MAX_INTERVALS_PER_TRACK:
                    result['failure']=dict(reason='prefix_contact_interval_budget',start_s=start,end_s=end)
                    return False
                gap=_gap(bank,times,target,extent,start,end)
                result['intervals_checked']+=1
                return gap
            broad=evaluate(0.,HOLD_S)
            if broad is not False and broad>CONTACT_EPS_M:
                result.update(ok=True,reason='whole_bank_hold_enclosure_separated',whole_hold_broadphase=True)
                minimum=broad
            else:
                stack=[(float(a),float(b)) for a,b in reversed(list(zip(times[:-1],times[1:])))]
                result['ok']=True
                while stack:
                    start,end=stack.pop();gap=evaluate(start,end)
                    if gap is False:
                        result['ok']=False;break
                    if gap>CONTACT_EPS_M:
                        minimum=min(minimum,gap);continue
                    if end-start<=MIN_INTERVAL_S+1e-12:
                        result['ok']=False
                        result['failure']=dict(reason='unresolved_bank_hull_contact',start_s=start,end_s=end,
                            enclosing_gap_lower_bound_m=gap)
                        break
                    middle=.5*(start+end);result['subdivisions']+=1
                    stack.extend(((middle,end),(start,middle)))
                result['reason']='adaptive_bank_hull_enclosures_separated' if result['ok'] else result['failure']['reason']
            result['minimum_certified_gap_lower_bound_m']=minimum if math.isfinite(minimum) else None
            proof['hypotheses'].append(result);proof['hypotheses_checked']+=1
            proof['intervals_checked']+=result['intervals_checked'];proof['subdivisions']+=result['subdivisions']
            if not result['ok']:failure=True
        proof['all_provided_hypotheses_checked']=proof['hypotheses_checked']==len(targets)
        proof['ok']=not failure and proof['all_provided_hypotheses_checked']
        proof['reason']='all_prefix_bank_hulls_separated' if proof['ok'] else 'prefix_bank_contact_not_certified'
        return proof
    except Exception as error:
        proof.update(ok=False,reason='prefix_contact_unavailable',detail=str(error))
        return proof

