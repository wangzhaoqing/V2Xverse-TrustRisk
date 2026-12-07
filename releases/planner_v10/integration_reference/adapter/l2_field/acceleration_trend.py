"""Retain CV and a measured world-frame vehicle acceleration trend.

No actor truth or scene identifier is read. This is a finite observed-motion
model, not a bound on arbitrary future behaviour.
"""
import numpy as np

MAX_ACCELERATION_MPS2 = 4.
MIN_TREND_MPS2 = 1.
MAX_SPEED_MPS = 35.
HISTORY_SAMPLES = 3


def base_track(track):
    support = track.get('acceleration_support')
    if support is None:
        return track
    out = dict(track)
    out['xy'] = support['base_xy']
    if support['base_extent_knots'] is None:
        out.pop('extent_knots',None)
    else:
        out['extent_knots'] = support['base_extent_knots']
    out.pop('acceleration_support',None)
    return out


def apply(tracks,dt,manager):
    if manager is None:
        return tracks
    pose = manager._current_ego_actor.get_transform()
    right,forward = pose.get_right_vector(),pose.get_forward_vector()
    basis = np.asarray([[right.x,forward.x],[right.y,forward.y]],dtype=float)
    now = float(manager._current_timestamp)
    memory = getattr(manager,'_round_acceleration_history',{})
    result = []
    live = set()
    for value in tracks:
        track = base_track(value)
        key = (track.get('source'),track.get('id'))
        live.add(key)
        if (track.get('source')=='low_lidar' or track.get('label')!=0
                or track.get('hits',0)<3 or (len(track['xy'])-1)*dt<=0.):
            result.append(track);continue
        xy = np.asarray(track['xy'],dtype=float)
        velocity = (xy[-1]-xy[0])/((len(xy)-1)*dt)
        world = basis@velocity
        stamp = now-float(track.get('age',0.))
        history = memory.get(key,[])
        if not history or stamp>history[-1][0]+1e-6:
            if history and stamp-history[-1][0]>1.:
                history=[]
            # Do not average an acceleration onset with old stopped motion.
            # Three observations retain the same minimum0.35s support span.
            history=(history+[(stamp,world.copy())])[-HISTORY_SAMPLES:]
            memory[key]=history
        if len(history)<3 or history[-1][0]-history[0][0]<.35:
            result.append(track);continue
        times=np.asarray([h[0] for h in history]);values=np.asarray([h[1] for h in history])
        centered=times-times.mean();squared=float(centered@centered)
        acceleration=np.sum(centered[:,None]*values,axis=0)/squared
        residual=float(np.sqrt(np.mean((values-values.mean(axis=0)-centered[:,None]*acceleration)**2)))
        speed=float(np.linalg.norm(world))
        if speed<=.75 or residual>.5:
            result.append(track);continue
        direction=world/speed
        longitudinal=float(acceleration@direction)
        if (abs(longitudinal)<MIN_TREND_MPS2
                or abs(longitudinal)<.7*float(np.linalg.norm(acceleration))):
            result.append(track);continue
        trend=float(np.clip(longitudinal,-MAX_ACCELERATION_MPS2,MAX_ACCELERATION_MPS2))
        times=float(track.get('age',0.))+np.arange(len(xy))*dt
        if trend>0.:
            moving=np.minimum(times,max(0.,MAX_SPEED_MPS-speed)/trend)
            travel=speed*moving+.5*trend*moving*moving+MAX_SPEED_MPS*(times-moving)
        else:
            moving=np.minimum(times,speed/-trend)
            travel=speed*moving+.5*trend*moving*moving
        extra=(travel-speed*times)[:,None]*(velocity/speed)
        body_forward=np.asarray([np.sin(track['yaw']),np.cos(track['yaw'])])
        body_right=np.asarray([body_forward[1],-body_forward[0]])
        growth=.5*np.abs(np.column_stack((extra@body_forward,extra@body_right)))
        original_sizes=track.get('extent_knots')
        sizes=np.repeat(np.asarray(track['extent'])[None,:],len(xy),axis=0) if original_sizes is None else np.asarray(original_sizes)
        out=dict(track,xy=(xy+.5*extra).tolist(),extent_knots=(sizes+growth).tolist())
        out['acceleration_support']=dict(contract='observed_world_velocity_trend_with_CV_retained_v1',
            history_samples=len(history),history_span_s=float(history[-1][0]-history[0][0]),
            fitted_acceleration_world_mps2=acceleration.tolist(),velocity_fit_residual_mps=residual,
            supported_longitudinal_acceleration_mps2=[min(0.,trend),max(0.,trend)],
            speed_clipped_at_zero_and_mps=MAX_SPEED_MPS,CV_body_and_motion_retained=True,
            base_xy=xy.tolist(),base_extent_knots=original_sizes,
            scope='measured trend interval, not arbitrary future acceleration')
        result.append(out)
    manager._round_acceleration_history={k:v for k,v in memory.items() if k in live}
    return result
