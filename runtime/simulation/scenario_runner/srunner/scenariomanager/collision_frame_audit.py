#!/usr/bin/env python

"""Side-channel CARLA collision frame audit.

The audit is disabled unless COLLISION_FRAME_AUDIT_DIR is set.  It never changes
ScenarioRunner criteria, traffic events, controls, or scoring.  When enabled it
keeps a bounded history of world actor states and writes one JSONL record for
each collision accepted by CollisionTest.
"""

from __future__ import print_function

from collections import deque
import json
import math
import os
import re
import threading


def _safe_call(callable_value, default=None):
    try:
        return callable_value()
    except Exception:  # Audit failures must never affect the evaluated agent.
        return default


def _number(value):
    try:
        value = float(value)
        if math.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass
    return None


def _vector(value):
    if value is None:
        return None
    return {
        "x": _number(getattr(value, "x", None)),
        "y": _number(getattr(value, "y", None)),
        "z": _number(getattr(value, "z", None)),
    }


def _rotation(value):
    if value is None:
        return None
    return {
        "pitch": _number(getattr(value, "pitch", None)),
        "yaw": _number(getattr(value, "yaw", None)),
        "roll": _number(getattr(value, "roll", None)),
    }


def _transform(value):
    if value is None:
        return None
    return {
        "location": _vector(getattr(value, "location", None)),
        "rotation": _rotation(getattr(value, "rotation", None)),
    }


def _distance(first, second):
    if first is None or second is None:
        return None
    try:
        dx = float(first.x) - float(second.x)
        dy = float(first.y) - float(second.y)
        dz = float(first.z) - float(second.z)
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    except (AttributeError, TypeError, ValueError):
        return None


def _safe_component(value):
    value = str(value or "unknown")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("._") or "unknown"


class CollisionFrameAudit(object):
    """Bounded frame history plus immutable collision callback records."""

    SCHEMA = "collision_frame_audit/v1"

    def __init__(self, ego_actor, directory=None, history_frames=256, radius=120.0):
        self.ego_actor = ego_actor
        self.directory = directory or os.environ.get("COLLISION_FRAME_AUDIT_DIR")
        self.enabled = bool(self.directory)
        self.history = deque(maxlen=max(8, int(history_frames)))
        self.pending = []
        self.radius = float(radius)
        self.lock = threading.RLock()
        self.latest_frame = None
        self.lifecycle = {}
        self.output_path = None

        if self.enabled:
            try:
                self.directory = os.path.abspath(os.path.expanduser(self.directory))
                if not os.path.isdir(self.directory):
                    os.makedirs(self.directory)
                ego_id = getattr(self.ego_actor, "id", "unknown")
                method = _safe_component(os.environ.get("TRUSTRISK_METHOD_TAG", "method"))
                route = _safe_component(os.environ.get("TRUSTRISK_ROUTE_ID", "route"))
                repeat = _safe_component(os.environ.get("TRUSTRISK_REPEAT_ID", "repeat"))
                filename = "collision_audit_{}_{}_{}_ego{}.jsonl".format(
                    method, route, repeat, ego_id)
                self.output_path = os.path.join(self.directory, filename)
            except Exception:
                # A bad audit path must not prevent agent construction.
                self.enabled = False
                self.output_path = None

    def _lifecycle_token(self, actor_id, type_id, frame):
        state = self.lifecycle.get(actor_id)
        if (state is None or state["type_id"] != type_id or
                int(frame) - state["last_frame"] > 1):
            generation = 1 if state is None else state["generation"] + 1
            state = {
                "type_id": type_id,
                "generation": generation,
                "first_frame": int(frame),
                "last_frame": int(frame),
            }
            self.lifecycle[actor_id] = state
        else:
            state["last_frame"] = int(frame)
        return "{}:{}:{}:{}".format(
            actor_id, type_id, state["generation"], state["first_frame"])

    def _actor_state(self, actor, frame, reference_location=None):
        if actor is None:
            return None
        actor_id = getattr(actor, "id", None)
        type_id = getattr(actor, "type_id", None)
        location = _safe_call(actor.get_location)
        transform = _safe_call(actor.get_transform)
        velocity = _safe_call(actor.get_velocity)
        angular_velocity = _safe_call(actor.get_angular_velocity)
        acceleration = _safe_call(actor.get_acceleration)
        attributes = getattr(actor, "attributes", {}) or {}
        bounding_box = getattr(actor, "bounding_box", None)
        parent = getattr(actor, "parent", None)
        return {
            "id": actor_id,
            "type_id": type_id,
            "is_alive": bool(getattr(actor, "is_alive", False)),
            "parent_id": getattr(parent, "id", None),
            "role_name": attributes.get("role_name"),
            "lifecycle_token": self._lifecycle_token(actor_id, type_id, frame),
            "location": _vector(location),
            "transform": _transform(transform),
            "velocity": _vector(velocity),
            "angular_velocity": _vector(angular_velocity),
            "acceleration": _vector(acceleration),
            "bounding_box_extent": _vector(getattr(bounding_box, "extent", None)),
            "distance_to_ego_m": _number(_distance(location, reference_location)),
        }

    def capture_frame(self, frame, game_time=None, carla_time=None):
        if not self.enabled or frame is None:
            return
        try:
            frame = int(frame)
            ego_location = _safe_call(self.ego_actor.get_location)
            ego_state = self._actor_state(self.ego_actor, frame, ego_location)
            actors = []
            world = _safe_call(self.ego_actor.get_world)
            world_actors = _safe_call(world.get_actors, []) if world is not None else []
            for actor in world_actors or []:
                type_id = str(getattr(actor, "type_id", ""))
                if not (type_id.startswith("vehicle.") or type_id.startswith("walker.")):
                    continue
                actor_location = _safe_call(actor.get_location)
                distance = _distance(actor_location, ego_location)
                if distance is not None and distance <= self.radius:
                    actors.append(self._actor_state(actor, frame, ego_location))
            actors.sort(key=lambda item: (-1 if item["id"] is None else item["id"]))
            snapshot = {
                "frame": frame,
                "game_time": _number(game_time),
                "carla_time": _number(carla_time),
                "ego": ego_state,
                "actors": actors,
            }
            with self.lock:
                # CollisionTest can update more than once in the same frame.
                if self.history and self.history[-1]["frame"] == frame:
                    self.history[-1] = snapshot
                else:
                    self.history.append(snapshot)
                self.latest_frame = frame
        except Exception:
            return

    def queue_collision(self, event, callback_frame=None, callback_game_time=None,
                        callback_carla_time=None, score_location=None):
        if not self.enabled:
            return
        try:
            other_actor = getattr(event, "other_actor", None)
            callback_frame = int(callback_frame) if callback_frame is not None else None
            ego_location = _safe_call(self.ego_actor.get_location)
            other_location = _safe_call(other_actor.get_location) if other_actor is not None else None
            event_frame = getattr(event, "frame", None)
            event_frame = int(event_frame) if event_frame is not None else None
            record = {
                "schema": self.SCHEMA,
                "event": {
                    "frame": event_frame,
                    "timestamp": _number(getattr(event, "timestamp", None)),
                    "transform": _transform(getattr(event, "transform", None)),
                    "normal_impulse": _vector(getattr(event, "normal_impulse", None)),
                    "other_actor_id": getattr(other_actor, "id", None),
                    "other_actor_type": getattr(other_actor, "type_id", None),
                },
                "callback": {
                    "frame": callback_frame,
                    "game_time": _number(callback_game_time),
                    "carla_time": _number(callback_carla_time),
                    "frame_lag": (callback_frame - event_frame
                                  if callback_frame is not None and event_frame is not None else None),
                    "ego": self._actor_state(
                        self.ego_actor, callback_frame or -1, ego_location),
                    "other_actor": self._actor_state(
                        other_actor, callback_frame or -1, ego_location),
                    "ego_to_other_distance_m": _number(_distance(ego_location, other_location)),
                    "score_location": _vector(score_location),
                },
            }
            with self.lock:
                self.pending.append(record)
        except Exception:
            return

    @staticmethod
    def _actor_from_snapshot(snapshot, actor_id):
        if snapshot is None:
            return None
        ego = snapshot.get("ego")
        if ego is not None and ego.get("id") == actor_id:
            return ego
        for actor in snapshot.get("actors", []):
            if actor.get("id") == actor_id:
                return actor
        return None

    def _resolve(self, record):
        event_frame = record["event"]["frame"]
        history = list(self.history)
        if not history:
            return {"match": "no_history", "frame_delta": None,
                    "snapshot": None, "event_other_actor": None, "context": []}
        if event_frame is None:
            chosen = history[-1]
            match = "event_frame_missing_latest"
            delta = None
        else:
            chosen = min(history, key=lambda item: abs(item["frame"] - event_frame))
            delta = chosen["frame"] - event_frame
            match = "exact" if delta == 0 else "nearest"
        if event_frame is None:
            context = history[-5:]
        else:
            context = [item for item in history
                       if event_frame - 2 <= item["frame"] <= event_frame + 2]
        return {
            "match": match,
            "frame_delta": delta,
            "snapshot": chosen,
            "event_other_actor": self._actor_from_snapshot(
                chosen, record["event"]["other_actor_id"]),
            "context": context,
        }

    def _ready(self, record, force):
        if force:
            return True
        event_frame = record["event"]["frame"]
        if event_frame is None or self.latest_frame is None:
            return True
        return self.latest_frame >= event_frame + 2

    def flush(self, force=False):
        if not self.enabled:
            return
        try:
            with self.lock:
                ready = [item for item in self.pending if self._ready(item, force)]
                self.pending = [item for item in self.pending if not self._ready(item, force)]
                rendered = []
                for record in ready:
                    output = dict(record)
                    output["resolution"] = self._resolve(record)
                    rendered.append(json.dumps(
                        output, sort_keys=True, separators=(",", ":"), allow_nan=False))
            if rendered:
                with open(self.output_path, "a") as output_file:
                    for line in rendered:
                        output_file.write(line + "\n")
                    output_file.flush()
        except Exception:
            # Restore nothing into the driving path; audit is deliberately fail-open.
            return
