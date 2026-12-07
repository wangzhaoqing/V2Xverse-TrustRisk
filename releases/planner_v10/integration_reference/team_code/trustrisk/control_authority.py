"""Control-ownership policy for TrustRisk-selected trajectories.

This module is intentionally dependency-free so the integration contract can
be regression-tested without importing CARLA, PyTorch, or V2Xverse.
"""


_NON_STEERING_MODES = frozenset(("emergency_brake", "hold", "post_bypass_yield"))


def requires_waypoint_steering(decision):
    """Return whether the V2X controller must steer from selected waypoints.

    Ordinary lane-change paths need lateral authority.  The same is true for
    ``post_bypass_lane``: although it is topologically a same-lane forward path
    and therefore has ``lane_change=False``, it is the committed temporary lane
    that must remain controller-owned until safe planner handoff.
    """
    if decision is None:
        return False

    control_mode = str(getattr(decision, "control_mode", ""))
    if control_mode in _NON_STEERING_MODES:
        return False

    selected = getattr(decision, "selected", None)
    path = getattr(selected, "path", None)
    if path is None:
        return False

    if bool(getattr(path, "lane_change", False)):
        return True

    path_name = str(getattr(path, "name", ""))
    generation_source = str(getattr(path, "generation_source", ""))
    return bool(
        path_name == "post_bypass_lane" or
        generation_source.startswith("post_bypass_")
    )

