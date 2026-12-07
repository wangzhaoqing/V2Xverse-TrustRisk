from __future__ import division, print_function

"""Read-only lane-health audit for MotionNet and future HiVT shadow runs."""

import math


def _lane_key(waypoint):
    if waypoint is None:
        return None
    return (
        getattr(waypoint, "road_id", None),
        getattr(waypoint, "section_id", None),
        getattr(waypoint, "lane_id", None),
    )


def _is_driving(waypoint):
    text = str(getattr(waypoint, "lane_type", "")).lower()
    return "driving" in text or text.endswith(".1")


def _is_junction(waypoint):
    try:
        return bool(getattr(waypoint, "is_junction", False))
    except Exception:
        return False


def _marking(waypoint, side):
    marking = getattr(
        waypoint,
        "left_lane_marking" if side == "left" else "right_lane_marking",
        None,
    )
    if marking is None:
        return {"type": "missing", "lane_change": "missing", "solid": False}
    marking_type = str(getattr(marking, "type", "missing"))
    permission = str(getattr(marking, "lane_change", "missing"))
    lower = marking_type.lower()
    return {
        "type": marking_type,
        "lane_change": permission,
        "solid": bool("solid" in lower and "broken" not in lower),
    }


class LaneComplianceMonitor(object):
    """No control output: it only records off-road, wrong-way and crossings."""

    def __init__(self):
        self.previous_waypoint = None
        self.offroad_frames = 0
        self.wrong_way_frames = 0
        self.prohibited_line_crossing_count = 0
        self.opposite_lane_entry_count = 0
        self.junction_corner_cut_frames = 0

    def inspect(self, ego_actor, timestamp=None):
        result = {
            "timestamp": timestamp,
            "available": False,
            "offroad": False,
            "wrong_way": False,
            "direction_dot": None,
            "speed_mps": None,
            "road_id": None,
            "section_id": None,
            "lane_id": None,
            "is_junction": False,
            "lane_transition": None,
            "junction_corner_cut": False,
        }
        if ego_actor is None:
            result["reason"] = "ego_missing"
            return result
        try:
            carla_map = ego_actor.get_world().get_map()
            location = ego_actor.get_location()
            exact = carla_map.get_waypoint(location, project_to_road=False)
            projected = carla_map.get_waypoint(location, project_to_road=True)
            velocity = ego_actor.get_velocity()
        except Exception as exc:
            result["reason"] = "carla_query_failed:{}".format(exc)
            return result

        result["available"] = True
        offroad = exact is None or not _is_driving(exact)
        waypoint = exact if exact is not None else projected
        result["offroad"] = bool(offroad)
        if offroad:
            self.offroad_frames += 1
        if waypoint is None:
            result["reason"] = "waypoint_missing"
            return result

        key = _lane_key(waypoint)
        result.update({
            "road_id": key[0],
            "section_id": key[1],
            "lane_id": key[2],
            "is_junction": _is_junction(waypoint),
        })
        result["junction_corner_cut"] = bool(offroad and _is_junction(projected))
        if result["junction_corner_cut"]:
            self.junction_corner_cut_frames += 1

        speed = math.hypot(float(velocity.x), float(velocity.y))
        result["speed_mps"] = speed
        if speed >= 0.5 and not _is_junction(waypoint):
            forward = waypoint.transform.get_forward_vector()
            dot = ((float(velocity.x) * float(forward.x) +
                    float(velocity.y) * float(forward.y)) / max(speed, 1e-6))
            result["direction_dot"] = dot
            result["wrong_way"] = bool(dot < -0.20)
            if result["wrong_way"]:
                self.wrong_way_frames += 1

        previous = self.previous_waypoint
        if previous is not None and _lane_key(previous) != key:
            previous_key = _lane_key(previous)
            source = previous.transform.location
            target = waypoint.transform.location
            try:
                right = previous.transform.get_right_vector()
                lateral = ((float(target.x) - float(source.x)) * float(right.x) +
                           (float(target.y) - float(source.y)) * float(right.y))
            except Exception:
                lateral = 0.0
            side = "right" if lateral >= 0.0 else "left"
            # A normal route traversal changes road/section keys at junction
            # connectors and road boundaries.  That is longitudinal topology
            # progress, not a lateral line crossing.  Only a lane-id change on
            # the same road, outside a junction, can consume a lane marking.
            same_road = bool(previous_key[0] == key[0])
            lane_id_changed = bool(previous_key[2] != key[2])
            lateral_change = bool(
                same_road and lane_id_changed and
                not _is_junction(previous) and not _is_junction(waypoint))
            marking = (_marking(previous, side) if lateral_change else
                       {"type": "not_applicable", "lane_change": "not_applicable",
                        "solid": False})
            prohibited = bool(lateral_change and marking["solid"])
            opposite = bool(
                lateral_change and
                previous_key[2] not in (None, 0) and key[2] not in (None, 0) and
                int(previous_key[2]) * int(key[2]) < 0)
            if prohibited:
                self.prohibited_line_crossing_count += 1
            if opposite:
                self.opposite_lane_entry_count += 1
            result["lane_transition"] = {
                "from": list(previous_key),
                "to": list(key),
                "side": side,
                "transition_kind": ("lateral_lane_change" if lateral_change
                                    else "route_topology_progress"),
                "marking": marking,
                "prohibited": prohibited,
                "opposite_lane": opposite,
            }
        self.previous_waypoint = waypoint
        result["cumulative"] = {
            "offroad_frames": self.offroad_frames,
            "wrong_way_frames": self.wrong_way_frames,
            "prohibited_line_crossing_count": self.prohibited_line_crossing_count,
            "opposite_lane_entry_count": self.opposite_lane_entry_count,
            "junction_corner_cut_frames": self.junction_corner_cut_frames,
        }
        result["reason"] = "ok"
        return result
