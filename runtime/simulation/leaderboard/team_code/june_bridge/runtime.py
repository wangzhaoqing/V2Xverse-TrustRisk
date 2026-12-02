from __future__ import division, print_function

"""Default-off, shadow-only research bridge around the existing MotionNet."""

import json
import os
from pathlib import Path

import numpy as np

from .contracts import SCHEMA_VERSION, normalize_source
from .lane_compliance import LaneComplianceMonitor


def _env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class JuneResearchBridge(object):
    """Collect HiVT/fusion evidence without changing planner or controller."""

    def __init__(self, ego_index=0, enabled=False, shadow_only=True,
                 output_path=None, max_source_age_s=1.0):
        self.ego_index = int(ego_index)
        self.enabled = bool(enabled)
        self.shadow_only = bool(shadow_only)
        # June invariant: active control is intentionally unsupported here.
        if self.enabled and not self.shadow_only:
            raise ValueError(
                "JuneResearchBridge is record-only; JUNE_SHADOW_ONLY must be 1")
        self.max_source_age_s = float(max_source_age_s)
        self.output_path = Path(output_path) if output_path else None
        self.lane_monitor = LaneComplianceMonitor()
        self.source_cache = {}
        if self.enabled and self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, ego_index=0):
        enabled = _env_bool("JUNE_BRIDGE_ENABLED", False)
        shadow_only = _env_bool("JUNE_SHADOW_ONLY", True)
        configured = os.environ.get("JUNE_BRIDGE_LOG")
        if configured:
            path = configured.format(ego_index=int(ego_index))
        else:
            save_path = os.environ.get("SAVE_PATH", "eval")
            path = str(Path(save_path) /
                       "june_shadow_trace_ego{}.jsonl".format(int(ego_index)))
        return cls(
            ego_index=ego_index,
            enabled=enabled,
            shadow_only=shadow_only,
            output_path=path,
            max_source_age_s=float(os.environ.get(
                "JUNE_MAX_SOURCE_AGE_S", "1.0")),
        )

    @property
    def motionnet_passthrough(self):
        return bool(self.enabled and self.shadow_only)

    def submit_source(self, source, predictions, source_timestamp,
                      delivery_timestamp, latency_steps=0, backend="hivt"):
        """Non-blocking adapter entry point for future low-rate HiVT workers."""
        records = normalize_source(
            source, predictions, source_timestamp, delivery_timestamp,
            latency_steps=latency_steps)
        self.source_cache[str(source)] = {
            "backend": str(backend),
            "source_timestamp": float(source_timestamp),
            "delivery_timestamp": float(delivery_timestamp),
            "latency_steps": int(latency_steps or 0),
            "records": records,
        }
        return len(records)

    def _live_sources(self, timestamp):
        live = {}
        status = {}
        for source, item in sorted(self.source_cache.items()):
            age = max(0.0, float(timestamp) - float(item["delivery_timestamp"]))
            available = bool(item["records"] and age <= self.max_source_age_s)
            status[source] = {
                "available": available,
                "backend": item["backend"],
                "age_s": age,
                "record_count": len(item["records"]),
            }
            if available:
                live[source] = item["records"]
        return live, status

    @staticmethod
    def _fallback_status(live):
        vehicle = bool(live.get("vehicle"))
        rsu = bool(live.get("rsu"))
        fusion = bool(live.get("fusion"))
        cv = bool(live.get("cv"))
        oracle = bool(live.get("oracle"))
        if fusion:
            return "hivt_fusion_shadow"
        if vehicle and rsu:
            return "vehicle_rsu_available_no_control"
        if vehicle:
            return "rsu_missing_vehicle_shadow"
        if rsu:
            return "vehicle_missing_rsu_shadow"
        if cv:
            return "hivt_missing_cv_shadow"
        if oracle:
            return "oracle_reference_shadow"
        return "all_prediction_sources_missing_motionnet_only"

    @staticmethod
    def _decision_payload(decision):
        if decision is None:
            return None
        if hasattr(decision, "to_dict"):
            try:
                return decision.to_dict()
            except Exception:
                pass
        selected = getattr(decision, "selected", None)
        return {
            "level": getattr(decision, "level", None),
            "state": getattr(decision, "state", None),
            "control_mode": getattr(decision, "control_mode", None),
            "reason": getattr(decision, "reason", None),
            "selected_path": getattr(getattr(selected, "path", None), "name", None),
        }

    def observe(self, timestamp, ego_actor, motionnet_waypoints,
                decision=None, source_predictions=None, control=None,
                frame_id=None, latency_steps=None):
        if not self.enabled:
            return None
        now = float(timestamp)
        for source, predictions in (source_predictions or {}).items():
            steps = int((latency_steps or {}).get(source, 0))
            source_time = now - 0.05 * steps
            self.submit_source(
                source, predictions, source_time, now,
                latency_steps=steps,
                backend="legacy_or_cv" if source in ("oracle", "cv") else "hivt")
        live, source_status = self._live_sources(now)
        planner_health = self.lane_monitor.inspect(ego_actor, timestamp=now)
        record = {
            "schema_version": SCHEMA_VERSION,
            "frame_id": frame_id,
            "timestamp": now,
            "ego_index": self.ego_index,
            "ego_actor_id": getattr(ego_actor, "id", None),
            "control_authority": "motionnet",
            "shadow_only": True,
            "motionnet_waypoints": _json_safe(motionnet_waypoints),
            "source_predictions": live,
            "source_status": source_status,
            "fallback_status": self._fallback_status(live),
            "risk_observation": _json_safe(self._decision_payload(decision)),
            "planner_health": _json_safe(planner_health),
            "control_output": _json_safe(control),
            "labels_are_offline_only": True,
        }
        if self.output_path is not None:
            with self.output_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(
                    record, ensure_ascii=False, separators=(",", ":")) + "\n")
        return record
