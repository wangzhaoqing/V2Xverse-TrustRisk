from __future__ import division, print_function

"""Small, Python-3.7-compatible contracts around the frozen TrustRisk core.

The legacy decision manager accepts arbitrary objects with prediction-like
attributes.  These classes make that implicit contract explicit without
changing the CARLA/V2Xverse policy implementation.
"""

import copy

import numpy as np


def _finite_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


class ActorPrediction(object):
    """One source's prediction for one actor.

    ``positions`` is either ``[T, 2]`` or ``[K, T, 2]`` in TrustRisk's
    documented ``[right, +forward]`` frame unless ``coord_order`` says
    otherwise.  A multi-modal prediction is deliberately not fused inside this
    class; ``selected_mode`` only exists for compatibility with the frozen core.
    """

    def __init__(self, actor_id, actor_type, positions, confidence=1.0,
                 uncertainty=0.0, source="unknown", current_position=None,
                 selected_mode=0, coord_order="right_forward", metadata=None):
        array = np.asarray(positions, dtype=np.float32)
        if array.ndim not in (2, 3) or array.shape[-1] < 2:
            raise ValueError("positions must have shape [T,2+] or [K,T,2+]")
        self.actor_id = actor_id
        self.actor_type = str(actor_type)
        self.positions = array[..., :2].copy()
        self.trajectory = self.positions
        self.confidence = float(confidence)
        self.uncertainty = float(uncertainty)
        self.source = str(source)
        self.selected_mode = int(selected_mode)
        self.coord_order = str(coord_order)
        self.metadata = dict(metadata or {})
        self.current_position = (
            None if current_position is None
            else np.asarray(current_position, dtype=np.float32).reshape(-1)[:2])
        self.current_xy = self.current_position

    def selected_positions(self):
        if self.positions.ndim == 2:
            return self.positions.copy()
        index = min(max(int(self.selected_mode), 0), self.positions.shape[0] - 1)
        return self.positions[index].copy()

    def copy_with(self, **changes):
        values = self.to_dict()
        values.update(changes)
        return ActorPrediction.from_dict(values)

    def to_dict(self):
        return {
            "actor_id": self.actor_id,
            "actor_type": self.actor_type,
            "positions": self.positions.tolist(),
            "confidence": float(self.confidence),
            "uncertainty": float(self.uncertainty),
            "source": self.source,
            "current_position": (
                None if self.current_position is None
                else self.current_position.tolist()),
            "selected_mode": int(self.selected_mode),
            "coord_order": self.coord_order,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, value, default_source="unknown"):
        return cls(
            actor_id=value.get("actor_id", value.get("track_id", value.get("id"))),
            actor_type=value.get("actor_type", value.get("type", "unknown")),
            positions=value.get("positions", value.get("trajectory")),
            confidence=value.get("confidence", value.get("score", 1.0)),
            uncertainty=value.get("uncertainty", value.get("sigma", 0.0)),
            source=value.get("source", default_source),
            current_position=value.get("current_position", value.get("current_xy")),
            selected_mode=value.get("selected_mode", 0),
            coord_order=value.get("coord_order", "right_forward"),
            metadata=value.get("metadata", {}),
        )

    @classmethod
    def from_legacy(cls, value, default_source="unknown"):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls.from_dict(value, default_source=default_source)

        def field(*names):
            for name in names:
                if hasattr(value, name):
                    return getattr(value, name)
            return None

        positions = field("positions", "trajectory")
        if positions is None:
            raise ValueError("legacy prediction has no positions/trajectory")
        confidence = field("confidence", "score", "probability")
        uncertainty = field("uncertainty", "sigma", "std")
        selected_mode = field("selected_mode")
        return cls(
            actor_id=field("actor_id", "track_id", "id"),
            actor_type=field("actor_type", "type") or "unknown",
            positions=positions,
            confidence=1.0 if confidence is None else confidence,
            uncertainty=0.0 if uncertainty is None else uncertainty,
            source=field("source") or default_source,
            current_position=field("current_position", "current_xy"),
            selected_mode=0 if selected_mode is None else selected_mode,
        )


class PredictionSet(object):
    def __init__(self, source, predictions=None, timestamp=None, metadata=None):
        self.source = str(source)
        self.timestamp = timestamp
        self.predictions = []
        for item in predictions or []:
            self.predictions.append(
                item if isinstance(item, ActorPrediction)
                else ActorPrediction.from_dict(item, default_source=self.source))
        self.metadata = dict(metadata or {})

    def by_actor_id(self):
        return {item.actor_id: item for item in self.predictions}

    def to_dict(self):
        return {
            "source": self.source,
            "timestamp": self.timestamp,
            "predictions": [item.to_dict() for item in self.predictions],
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, value, default_source="unknown"):
        return cls(
            source=value.get("source", default_source),
            timestamp=value.get("timestamp"),
            predictions=value.get("predictions", []),
            metadata=value.get("metadata", {}),
        )

    @classmethod
    def from_legacy(cls, source, predictions, timestamp=None, metadata=None):
        return cls(
            source=source,
            timestamp=timestamp,
            predictions=[
                ActorPrediction.from_legacy(item, default_source=source)
                for item in predictions or []
            ],
            metadata=metadata,
        )


class TrustEstimate(object):
    def __init__(self, actor_id, vehicle_weight=0.0, rsu_weight=0.0,
                 mean_disagreement=0.0, final_disagreement=0.0,
                 confidence_gap=0.0, reason="none"):
        self.actor_id = actor_id
        self.vehicle_weight = float(vehicle_weight)
        self.rsu_weight = float(rsu_weight)
        self.mean_disagreement = float(mean_disagreement)
        self.final_disagreement = float(final_disagreement)
        self.confidence_gap = float(confidence_gap)
        self.reason = str(reason)

    def to_dict(self):
        return {
            "actor_id": self.actor_id,
            "vehicle_weight": self.vehicle_weight,
            "rsu_weight": self.rsu_weight,
            "mean_disagreement": self.mean_disagreement,
            "final_disagreement": self.final_disagreement,
            "confidence_gap": self.confidence_gap,
            "reason": self.reason,
        }


class SceneFrame(object):
    """Replayable input for one decision cycle."""

    def __init__(self, timestamp, ego_speed, raw_waypoints,
                 prediction_sets=None, desired_speed=None, expected=None,
                 metadata=None):
        self.timestamp = float(timestamp)
        self.ego_speed = float(ego_speed)
        points = np.asarray(raw_waypoints, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("raw_waypoints must have shape [T,2+]")
        self.raw_waypoints = points[:, :2].copy()
        self.prediction_sets = {}
        for name, value in (prediction_sets or {}).items():
            self.prediction_sets[str(name)] = (
                value if isinstance(value, PredictionSet)
                else PredictionSet.from_dict(value, default_source=str(name)))
        self.desired_speed = (
            None if desired_speed is None else float(desired_speed))
        self.expected = dict(expected or {})
        self.metadata = dict(metadata or {})

    def prediction_set(self, source):
        return self.prediction_sets.get(str(source))

    def to_dict(self):
        return {
            "timestamp": self.timestamp,
            "ego_speed": self.ego_speed,
            "raw_waypoints": self.raw_waypoints.tolist(),
            "prediction_sets": {
                name: value.to_dict()
                for name, value in self.prediction_sets.items()
            },
            "desired_speed": self.desired_speed,
            "expected": copy.deepcopy(self.expected),
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, value):
        return cls(
            timestamp=value.get("timestamp", 0.0),
            ego_speed=value.get("ego_speed", 0.0),
            raw_waypoints=value.get("raw_waypoints", []),
            prediction_sets=value.get("prediction_sets", {}),
            desired_speed=value.get("desired_speed"),
            expected=value.get("expected", {}),
            metadata=value.get("metadata", {}),
        )


class DecisionOutput(object):
    """Stable output boundary; ``legacy_result`` remains available to CARLA."""

    def __init__(self, level, state, control_mode, reason, selected_path,
                 waypoints, prediction_source, trust_estimates=None,
                 cumulative_metrics=None, legacy_result=None):
        self.level = int(level)
        self.state = str(state)
        self.control_mode = str(control_mode)
        self.reason = str(reason)
        self.selected_path = str(selected_path)
        self.waypoints = np.asarray(waypoints, dtype=np.float32)
        self.prediction_source = str(prediction_source)
        self.trust_estimates = list(trust_estimates or [])
        self.cumulative_metrics = dict(cumulative_metrics or {})
        self.legacy_result = legacy_result

    @classmethod
    def from_legacy(cls, result, prediction_source, trust_estimates=None):
        selected = getattr(result, "selected", None)
        path = getattr(selected, "path", None)
        selected_name = getattr(path, "name", "none")
        return cls(
            level=getattr(result, "level", -1),
            state=getattr(result, "state", "UNKNOWN"),
            control_mode=getattr(
                result, "control_mode",
                getattr(result, "execution_mode", "unknown")),
            reason=getattr(result, "reason", "none"),
            selected_path=selected_name,
            waypoints=getattr(result, "waypoints", []),
            prediction_source=prediction_source,
            trust_estimates=trust_estimates,
            cumulative_metrics=getattr(result, "cumulative_metrics", {}),
            legacy_result=result,
        )

    def to_dict(self):
        return {
            "level": self.level,
            "state": self.state,
            "control_mode": self.control_mode,
            "reason": self.reason,
            "selected_path": self.selected_path,
            "waypoints": self.waypoints.tolist(),
            "prediction_source": self.prediction_source,
            "trust_estimates": [item.to_dict() for item in self.trust_estimates],
            "cumulative_metrics": copy.deepcopy(self.cumulative_metrics),
        }
