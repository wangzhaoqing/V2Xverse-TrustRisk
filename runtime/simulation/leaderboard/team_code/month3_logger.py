from __future__ import division, print_function

"""Non-invasive Month-3 benchmark recorder for V2Xverse.

The recorder is disabled unless ``MONTH3_LOG_PATH`` is set.  It never returns
values to the planner/controller and does not retain sensor arrays.  Actor GT
and the LiDAR-visibility proxy are evaluation labels only, not observations
made available to the driving policy.
"""

import copy
import json
import os
from pathlib import Path


def _json_value(value):
    """Convert common CARLA/Numpy values to JSON-safe, bounded structures."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_value(value.tolist())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _point_count(value):
    try:
        return int(len(value))
    except Exception:
        return None


def _timestamp_seconds(timestamp, step):
    """Return one numeric clock shared by logger and prediction probe."""
    if hasattr(timestamp, "elapsed_seconds"):
        return float(timestamp.elapsed_seconds)
    try:
        return float(timestamp)
    except (TypeError, ValueError):
        return float(step) * 0.05


class Month3Logger(object):
    """Append one compact JSON record per PnP decision cycle."""

    MEASUREMENT_KEYS = (
        "lidar_pose_x", "lidar_pose_y", "lidar_pose_z", "theta", "speed",
        "compass", "command", "target_point", "gps", "lidar_pose_gps_x",
        "lidar_pose_gps_y",
    )

    def __init__(self, path, every=1, flush_every=1, visibility=True,
                 run_label=None, case_id=None, method=None, seed=None,
                 condition=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")
        self.every = max(1, int(every))
        self.flush_every = max(1, int(flush_every))
        self.visibility = bool(visibility)
        self.run_label = run_label or "unspecified"
        self.case_id = case_id or "unspecified"
        self.method = method or "unspecified"
        self.seed = None if seed in (None, "") else int(seed)
        self.condition = condition or "unspecified"
        self.count = 0

    @classmethod
    def from_env(cls):
        path = os.environ.get("MONTH3_LOG_PATH", "").strip()
        if not path:
            return None
        return cls(
            path=path,
            every=os.environ.get("MONTH3_LOG_EVERY", "1"),
            flush_every=os.environ.get("MONTH3_LOG_FLUSH_EVERY", "1"),
            visibility=os.environ.get("MONTH3_LOG_VISIBILITY", "1") != "0",
            run_label=os.environ.get("MONTH3_RUN_LABEL", "unspecified"),
            case_id=os.environ.get("HIGHRISK_CASE_ID", "unspecified"),
            method=os.environ.get("HIGHRISK_METHOD", "unspecified"),
            seed=os.environ.get("HIGHRISK_SEED", ""),
            condition=os.environ.get("HIGHRISK_PROFILE", "unspecified"),
        )

    def _source_summary(self, source, item):
        if item is None:
            return {"source": source, "available": False}
        measurements = item.get("measurements", {}) if isinstance(item, dict) else {}
        selected = {}
        for key in self.MEASUREMENT_KEYS:
            if key in measurements:
                selected[key] = _json_value(measurements[key])
        lidar = item.get("lidar") if isinstance(item, dict) else None
        return {
            "source": source,
            "available": True,
            "measurement": selected,
            "lidar_point_count": _point_count(lidar),
        }

    @staticmethod
    def _copy_lidar(item):
        if not isinstance(item, dict):
            return None
        lidar = item.get("lidar")
        try:
            # Numpy's copy is a full buffer copy; for list-backed test inputs
            # use deepcopy so a nested point row cannot leak a mutation back.
            if isinstance(lidar, list):
                return copy.deepcopy(lidar)
            return lidar.copy()
        except Exception:
            return None

    def _visibility_proxy(self, collector, item):
        """Return GT-box/LiDAR visibility labels without mutating input LiDAR."""
        if not self.visibility or item is None:
            return None
        if not hasattr(collector, "collect_actor_data_with_visibility"):
            return {"unavailable_reason": "collector_method_missing"}
        measurements = item.get("measurements", {}) if isinstance(item, dict) else {}
        lidar_copy = self._copy_lidar(item)
        if lidar_copy is None:
            return {"unavailable_reason": "lidar_missing_or_uncopyable"}
        try:
            return _json_value(
                collector.collect_actor_data_with_visibility(measurements, lidar_copy))
        except Exception as error:
            return {"unavailable_reason": "visibility_error", "error": str(error)}

    @staticmethod
    def _controls(controls):
        result = []
        for control in controls or []:
            result.append({
                "throttle": _json_value(getattr(control, "throttle", None)),
                "steer": _json_value(getattr(control, "steer", None)),
                "brake": _json_value(getattr(control, "brake", None)),
                "hand_brake": _json_value(getattr(control, "hand_brake", None)),
                "reverse": _json_value(getattr(control, "reverse", None)),
                "gear": _json_value(getattr(control, "gear", None)),
            })
        return result

    @staticmethod
    def _decision_trace(collector):
        """Read the already-computed TrustRisk decision without affecting it.

        Current Oracle builds retain a JSON-safe decision frame in each
        manager's debug ring buffer.  Older/baseline builds still emit an
        explicit OFF row, so downstream code never has to infer whether a
        missing decision means L0 or missing instrumentation.
        """
        enabled = bool(getattr(collector, "trust_risk_enabled", False))
        mode = str(getattr(collector, "trust_risk_mode", "off"))
        managers = list(getattr(collector, "trust_risk_decision", []) or [])
        levels = list(getattr(collector, "last_trust_risk_level", []) or [])
        states = list(getattr(collector, "last_trust_risk_state", []) or [])
        count = max(len(managers), len(levels), len(states), 1)
        rows = []
        for index in range(count):
            manager = managers[index] if index < len(managers) else None
            frame = None
            buffer_value = getattr(manager, "debug_buffer", None)
            if buffer_value:
                try:
                    frame = copy.deepcopy(buffer_value[-1])
                except Exception:
                    frame = None
            level = levels[index] if index < len(levels) else -1
            state = states[index] if index < len(states) else "OFF"
            cumulative = None
            tracker = getattr(manager, "tracker", None)
            if tracker is not None and hasattr(tracker, "summary"):
                try:
                    cumulative = tracker.summary()
                except Exception:
                    cumulative = None
            rows.append({
                "ego_index": index,
                "enabled": enabled,
                "prediction_source": mode if enabled else "baseline_model",
                "level": int(level) if level is not None else -1,
                "state": str(state),
                "decision": _json_value(frame),
                "cumulative_metrics": _json_value(cumulative),
            })
        return rows

    def write_frame(self, timestamp, step, ego_data, rsu_data, controls,
                    collector):
        if int(step) % self.every:
            return
        try:
            actor_gt = (_json_value(collector.collect_actor_data())
                        if hasattr(collector, "collect_actor_data") else {})
        except Exception as error:
            actor_gt = {"unavailable_reason": "actor_gt_error", "error": str(error)}

        vehicle_rows = []
        for index, item in enumerate(ego_data or []):
            row = self._source_summary("vehicle", item)
            row["vehicle_index"] = index
            row["visibility_proxy"] = self._visibility_proxy(collector, item)
            vehicle_rows.append(row)

        rsu_rows = []
        for index, item in enumerate(rsu_data or []):
            row = self._source_summary("rsu", item)
            row["rsu_index"] = index
            row["visibility_proxy"] = self._visibility_proxy(collector, item)
            rsu_rows.append(row)

        record = {
            "schema_version": "month3_logger_v2",
            "run_label": self.run_label,
            "case_id": self.case_id,
            "method": self.method,
            "seed": self.seed,
            "condition": self.condition,
            "timestamp": _timestamp_seconds(timestamp, step),
            "step": int(step),
            "actor_gt_world": actor_gt,
            "vehicle_sources": vehicle_rows,
            "rsu_sources": rsu_rows,
            "decision_trace": self._decision_trace(collector),
            "control_output": self._controls(controls),
            "label_notice": (
                "actor_gt_world and visibility_proxy are offline evaluation "
                "labels; neither is passed to the driving policy"),
        }
        self.handle.write(json.dumps(record, ensure_ascii=False,
                                     separators=(",", ":")) + "\n")
        self.count += 1
        if self.count % self.flush_every == 0:
            self.handle.flush()

    def close(self):
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()
