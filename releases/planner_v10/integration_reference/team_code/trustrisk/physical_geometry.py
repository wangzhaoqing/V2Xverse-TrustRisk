"""Dependency-light geometry shared by risk evaluation and offline tests.

Coordinates are [right, forward], metres and seconds throughout.
"""
import numpy as np


def axes(yaw):
    yaw = np.asarray(yaw)
    return np.stack([np.sin(yaw), np.cos(yaw)], -1), np.stack(
        [np.cos(yaw), -np.sin(yaw)], -1)


def box_gap(delta, ego_yaw, other_yaw, ego_extent, other_extent):
    """SAT signed separation; <=0 means oriented rectangles overlap.

    A positive value is a conservative lower bound on Euclidean clearance.
    Extents are (half length, half width); inputs broadcast over time.
    """
    delta = np.asarray(delta, dtype=float)
    ef, er = axes(ego_yaw)
    af, ar = axes(other_yaw)
    gaps = []
    for axis in (ef, er, af, ar):
        e = (ego_extent[0] * np.abs(np.sum(ef * axis, axis=-1)) +
             ego_extent[1] * np.abs(np.sum(er * axis, axis=-1)))
        a = (other_extent[0] * np.abs(np.sum(af * axis, axis=-1)) +
             other_extent[1] * np.abs(np.sum(ar * axis, axis=-1)))
        gaps.append(np.abs(np.sum(delta * axis, axis=-1)) - e - a)
    return np.max(np.stack(gaps), axis=0)


def path_yaws(points):
    points = np.asarray(points, dtype=float)
    delta = np.diff(np.vstack([np.zeros((1, 2)), points]), axis=0)
    last = 0.0
    yaws = []
    for vector in delta:
        if np.linalg.norm(vector) > 1e-5:
            last = float(np.arctan2(vector[0], vector[1]))
        yaws.append(last)
    return np.unwrap(yaws)


def sample_path(points, dt, times):
    points = np.asarray(points, dtype=float)
    knots = np.arange(len(points) + 1) * dt
    positions = np.vstack([np.zeros((1, 2)), points])
    return np.stack([np.interp(times, knots, positions[:, i])
                     for i in (0, 1)], axis=-1)


def bounded_progress(speed, target, times, acceleration=1.5, deceleration=3.0,
                     latency=0.2):
    """Distance during response latency, then bounded acceleration/braking."""
    speed, target = max(0.0, float(speed)), max(0.0, float(target))
    t = np.asarray(times, dtype=float)
    sign = 1.0 if target >= speed else -1.0
    rate = acceleration if sign > 0 else deceleration
    change_time = abs(target - speed) / rate
    moving_time = np.maximum(t - latency, 0.0)
    ramp = np.minimum(moving_time, change_time)
    return (speed * np.minimum(t, latency) + speed * ramp +
            0.5 * sign * rate * ramp ** 2 +
            target * np.maximum(moving_time - change_time, 0.0))


def curvature_path(distance, curvature):
    """Bicycle-model constant steering rollout in [right, forward]."""
    s = np.asarray(distance, dtype=float)
    k = float(curvature)
    if abs(k) < 1e-6:
        return np.stack([np.zeros_like(s), s], -1)
    return np.stack([(1.-np.cos(k*s))/k, np.sin(k*s)/k], -1)
