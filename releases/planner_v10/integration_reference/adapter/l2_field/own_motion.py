"""Causal own-body turning state from consecutive native poses.

A requested steer is an actuator input, not the current executed curvature.
Pose differencing avoids version-dependent angular-velocity API units. The
existing commanded-steer model remains the fallback at rest/missing data.
"""
import math


def observe(agent,actor,timestamp):
    if actor is None:return
    now=float(timestamp.elapsed_seconds) if hasattr(timestamp,'elapsed_seconds') else float(timestamp)
    pose=actor.get_transform();velocity=actor.get_velocity();forward=pose.get_forward_vector()
    speed=float(velocity.x*forward.x+velocity.y*forward.y+velocity.z*forward.z)
    yaw=float(pose.rotation.yaw)
    previous=getattr(agent,'_round_own_pose_sample',None)
    evidence=dict(now=now,yaw_deg=yaw,forward_speed_mps=speed,curvature_inv_m=None,
        source='own_native_pose_and_velocity_only')
    if previous is not None:
        interval=now-previous['now']
        if 0.<interval<=.1+1e-6 and speed>.3:
            rate=math.radians((yaw-previous['yaw_deg']+180.)%360.-180.)/interval
            evidence.update(curvature_inv_m=rate/speed,yaw_rate_rad_s=rate,interval_s=interval)
    agent._round_own_pose_sample=evidence


def install(lattice):
    if getattr(lattice,'_round_measured_curvature_installed',False):return
    original=lattice._current_curvature
    def current(manager):
        evidence=getattr(manager,'_round_own_motion',None)
        if (evidence is not None and evidence.get('curvature_inv_m') is not None
                and abs(evidence['now']-manager._current_timestamp)<=1e-6):
            value=float(evidence['curvature_inv_m'])
            if math.isfinite(value):return value
        return original(manager)
    lattice._current_curvature=current
    lattice._round_measured_curvature_installed=True
