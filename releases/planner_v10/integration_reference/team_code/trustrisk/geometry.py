from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def _pose_xy_yaw(transform_or_pose: object) -> Tuple[float, float, float]:
    """Accept a CARLA Transform or a simple (x, y, yaw_deg) tuple."""
    if hasattr(transform_or_pose, "location") and hasattr(transform_or_pose, "rotation"):
        x = float(transform_or_pose.location.x)
        y = float(transform_or_pose.location.y)
        yaw_deg = float(transform_or_pose.rotation.yaw)
        return x, y, yaw_deg
    pose = list(transform_or_pose)  # type: ignore[arg-type]
    if len(pose) != 3:
        raise ValueError("pose must be CARLA Transform or (x, y, yaw_deg)")
    return float(pose[0]), float(pose[1]), float(pose[2])


def local_to_world(local_xy: Sequence[float], ego_transform: object) -> np.ndarray:
    """V2Xverse local [right, forward] -> CARLA world [x, y]."""
    right, forward = float(local_xy[0]), float(local_xy[1])
    x0, y0, yaw_deg = _pose_xy_yaw(ego_transform)
    yaw = np.deg2rad(yaw_deg)
    forward_vec = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
    right_vec = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    return np.array([x0, y0], dtype=np.float32) + forward * forward_vec + right * right_vec


def world_to_local(world_xy: Sequence[float], ego_transform: object) -> np.ndarray:
    """CARLA world [x, y] -> V2Xverse local [right, forward]."""
    x0, y0, yaw_deg = _pose_xy_yaw(ego_transform)
    yaw = np.deg2rad(yaw_deg)
    delta = np.asarray(world_xy, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)
    forward_vec = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
    right_vec = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    return np.array([np.dot(delta, right_vec), np.dot(delta, forward_vec)], dtype=np.float32)


def bbox_center_radius(corners: np.ndarray) -> Tuple[np.ndarray, float]:
    corners = np.asarray(corners, dtype=np.float32)
    if corners.ndim != 2 or corners.shape[1] < 2:
        raise ValueError("corners must have shape [N, >=2]")
    planar = corners[:4, :2]
    center = planar.mean(axis=0)
    radius = float(np.max(np.linalg.norm(planar - center[None, :], axis=1)))
    return center, radius
