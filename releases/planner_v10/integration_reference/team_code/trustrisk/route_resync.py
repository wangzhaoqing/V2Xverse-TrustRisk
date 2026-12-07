from __future__ import division, print_function

"""Small, dependency-light helpers for post-bypass route resynchronisation.

V2Xverse ``target_point`` uses ``[right, -forward]`` in the ego frame.  A
positive second component therefore denotes a point behind the vehicle.
"""

import math

import numpy as np


LANE_FOLLOW_COMMAND = 4


def planner_target_is_forward(target, behind_margin=0.25):
    """Return ``(ok, reason)`` for a native V2Xverse local target point."""
    try:
        value = np.asarray(target, dtype=np.float64).reshape(-1)
    except Exception:
        return False, "planner_target_invalid"
    if value.size < 2 or not np.all(np.isfinite(value[:2])):
        return False, "planner_target_invalid"
    native_y = float(value[1])
    if native_y > float(behind_margin):
        return False, "planner_target_behind:{:.2f}".format(native_y)
    return True, "planner_target_forward:{:.2f}".format(native_y)


def _command_value(item):
    try:
        return int(item[1].value)
    except Exception:
        return None


def _local_point(point, position, rotation):
    world_delta = np.asarray(point, dtype=np.float64).reshape(2) - np.asarray(
        position, dtype=np.float64).reshape(2)
    return np.asarray(rotation, dtype=np.float64).reshape(2, 2).T.dot(world_delta)


def find_post_bypass_resync_pop_count(
        route, position, rotation, behind_margin=0.25,
        forward_margin=0.75, max_scan_distance=40.0, max_points=32):
    """Find a conservative number of stale route nodes to discard.

    Resynchronisation is intentionally usable only by the caller while the
    TrustRisk post-bypass bridge is active.  It refuses to cross a non-lane-
    follow command, so an intended intersection turn/U-turn is not erased.

    The returned count makes the first verified forward point become
    ``route[1]``, matching ``RoutePlanner.run_step`` semantics.
    """
    if route is None or len(route) <= 2:
        return 0, "route_resync_insufficient_route"

    try:
        current_local = _local_point(route[1][0], position, rotation)
    except Exception:
        return 0, "route_resync_invalid_geometry"

    current_ok, current_reason = planner_target_is_forward(
        current_local, behind_margin=behind_margin)
    if current_ok:
        return 0, "route_resync_not_needed:" + current_reason

    cumulative = 0.0
    upper = min(len(route), int(max_points) + 1)
    for index in range(2, upper):
        try:
            previous = np.asarray(route[index - 1][0], dtype=np.float64)
            current = np.asarray(route[index][0], dtype=np.float64)
            segment = float(np.linalg.norm(current - previous))
        except Exception:
            return 0, "route_resync_invalid_route_point"
        if not math.isfinite(segment):
            return 0, "route_resync_invalid_route_point"
        cumulative += segment
        if cumulative > float(max_scan_distance):
            break

        # Never discard a route instruction.  All nodes that would be skipped
        # must be ordinary lane-follow nodes.
        skipped_commands = [_command_value(route[item])
                            for item in range(1, index)]
        if any(value != LANE_FOLLOW_COMMAND for value in skipped_commands):
            return 0, "route_resync_blocked_by_route_command"

        local = _local_point(route[index][0], position, rotation)
        if float(local[1]) <= -float(forward_margin):
            return index - 1, "route_resync_forward_candidate:{:.2f}".format(
                float(local[1]))

    return 0, "route_resync_no_forward_candidate"

