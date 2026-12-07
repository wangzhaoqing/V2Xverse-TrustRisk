"""Actual decision-clock motion metrics, never inferred from requested speed."""
import json
import math
import statistics


def percentile(values,q):
    ordered=sorted(values)
    if not ordered:return None
    index=(len(ordered)-1)*q
    low=int(index);high=min(low+1,len(ordered)-1)
    return ordered[low]+(index-low)*(ordered[high]-ordered[low])


def magnitude(values):
    values=[abs(v) for v in values]
    return dict(samples=len(values),rms=math.sqrt(sum(v*v for v in values)/len(values)) if values else None,
                p95=percentile(values,.95),maximum=max(values) if values else None)


def measure(samples):
    acceleration=[];lateral=[];jerk=[];previous=None;last_acceleration=None
    hard_brake_entries=l0_hard_brake_entries=0
    braking=l0_braking=False
    measured_seconds=0.;distance=0.;stopped_seconds=0.;stop_episodes=[];stop_since=None
    gaps=0;periods=[]
    for row in samples:
        now,speed,yaw,brake,level=[row[k] for k in ('time','speed','yaw','brake','level')]
        if not all(math.isfinite(x) for x in (now,speed,yaw,brake)):
            raise ValueError('Nonfinite observed motion')
        current_braking=brake>=.95
        current_l0=current_braking and level==0
        hard_brake_entries+=int(current_braking and not braking)
        l0_hard_brake_entries+=int(current_l0 and not l0_braking)
        braking,l0_braking=current_braking,current_l0
        if previous is not None:
            dt=now-previous['time']
            if dt<=0:raise ValueError('Nonmonotonic motion clock')
            if dt>.250001:
                gaps+=1;last_acceleration=None
                if stop_since is not None and previous['time']-stop_since>=.5:
                    stop_episodes.append(previous['time']-stop_since)
                stop_since=None
            else:
                periods.append(dt);measured_seconds+=dt
                distance+=.5*(speed+previous['speed'])*dt
                acc=(speed-previous['speed'])/dt
                acceleration.append(acc)
                midpoint=.5*(now+previous['time'])
                if last_acceleration is not None:
                    jerk.append((acc-last_acceleration[1])/(midpoint-last_acceleration[0]))
                last_acceleration=midpoint,acc
                dyaw=(yaw-previous['yaw']+math.pi)%(2*math.pi)-math.pi
                lateral.append(.5*(speed+previous['speed'])*dyaw/dt)
                # Conservative sampled duration; intervals straddling threshold
                # are not counted wholly as a stop.
                if speed<.1 and previous['speed']<.1:
                    stopped_seconds+=dt
                    if stop_since is None:stop_since=previous['time']
                elif stop_since is not None:
                    if previous['time']-stop_since>=.5:stop_episodes.append(previous['time']-stop_since)
                    stop_since=None
        previous=row
    if previous is not None and stop_since is not None and previous['time']-stop_since>=.5:
        stop_episodes.append(previous['time']-stop_since)
    return dict(contract='actual_navigation_decision_clock_flow_v1',samples=len(samples),
        clock_gaps_over_250ms=gaps,median_sampling_s=statistics.median(periods) if periods else None,
        measured_seconds=measured_seconds,actual_distance_m=distance,
        mean_speed_mps=distance/measured_seconds if measured_seconds else None,
        sampled_stopped_seconds=stopped_seconds,stop_episodes_at_least_500ms=len(stop_episodes),
        longest_stop_episode_s=max(stop_episodes) if stop_episodes else 0.,
        full_brake_entries=hard_brake_entries,l0_full_brake_entries=l0_hard_brake_entries,
        acceleration_mps2=magnitude(acceleration),jerk_mps3=magnitude(jerk),
        lateral_acceleration_mps2=magnitude(lateral),
        scope='Same-step executed brake and own forward speed; simulation clock and own yaw from HUD. Raw finite differences at decision cadence, unsmoothed; not occupant-measured comfort. Failure-shortened travel is not efficiency improvement.')


def from_trial(trial):
    hud={}
    with (trial/'decision_hud.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if r.get('scene'):hud[r['step']]=r
    rows=[]
    with (trial/'M2_C0_navigation_control.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line);h=hud[r['step']]
            rows.append(dict(time=float(h['scene'][1]),speed=max(0.,float(r['ego_speed'])),
                yaw=math.radians(float(h['scene'][5])),brake=float(r['brake']),level=int(h['level'])))
    result=measure(rows)
    if not rows:raise ValueError('No matched own motion samples')
    return result
