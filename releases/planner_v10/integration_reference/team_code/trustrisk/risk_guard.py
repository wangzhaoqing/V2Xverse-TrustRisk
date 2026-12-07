from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from .types import RiskReport, TrajectoryPrediction


DEFAULT_CONFIG: Dict[str, object] = {
    "future_dt": 0.2,
    "class_weight": {0: 1.0, 1: 1.55, 3: 1.30},
    "class_radius": {0: 2.40, 1: 0.85, 3: 1.25},
    "warning_risk": 0.32,
    "recommend_risk": 0.62,
    "emergency_risk": 1.05,
    "warning_clearance": 3.0,
    "recommend_clearance": 1.6,
    "emergency_clearance": 0.45,
    "warning_scale": 0.78,
    "recommend_scale": 0.48,
    "emergency_scale": 0.0,
}


class RiskGuard:
    def __init__(self, config: Dict[str, object] = None) -> None:
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)

    def assess(
        self,
        ego_waypoints: np.ndarray,
        predictions: Sequence[TrajectoryPrediction],
    ) -> RiskReport:
        waypoints = np.asarray(ego_waypoints, dtype=np.float32)
        if waypoints.ndim != 2 or waypoints.shape[1] != 2:
            raise ValueError("ego_waypoints must have shape [T, 2]")
        if len(predictions) == 0:
            return RiskReport(level=0, max_risk=0.0, min_clearance=999.0)

        class_weight = self.config["class_weight"]
        class_radius = self.config["class_radius"]
        max_risk = 0.0
        min_clearance = 999.0
        critical_track_id = -1
        critical_label = -1
        critical_step = -1
        details = []

        for pred in predictions:
            n = min(len(waypoints), len(pred.positions))
            if n <= 0:
                continue
            label_weight = float(class_weight.get(pred.label, 1.0))  # type: ignore[union-attr]
            default_radius = float(class_radius.get(pred.label, 1.5))  # type: ignore[union-attr]
            object_radius = float(pred.metadata.get("radius", default_radius))
            for step in range(n):
                distance = float(np.linalg.norm(waypoints[step] - pred.positions[step]))
                uncertainty_margin = 1.25 * float(pred.sigma[step])
                clearance = distance - object_radius - uncertainty_margin
                t = (step + 1) * float(self.config["future_dt"])
                effective_sigma = max(float(pred.sigma[step]) + 0.65, 0.35)
                positive_clearance = max(clearance, 0.0)
                risk = (
                    label_weight
                    * float(pred.confidence)
                    * np.exp(-0.5 * (positive_clearance / effective_sigma) ** 2)
                    * np.exp(-0.12 * t)
                )
                if clearance < 0.0:
                    risk += label_weight * float(pred.confidence) * (1.0 + min(-clearance, 2.0))
                min_clearance = min(min_clearance, clearance)
                if risk > max_risk:
                    max_risk = float(risk)
                    critical_track_id = int(pred.track_id)
                    critical_label = int(pred.label)
                    critical_step = int(step)
            details.append(
                {
                    "track_id": int(pred.track_id),
                    "label": int(pred.label),
                    "confidence": float(pred.confidence),
                    "source": pred.source,
                }
            )

        emergency = (
            max_risk >= float(self.config["emergency_risk"])
            or min_clearance <= float(self.config["emergency_clearance"])
        )
        recommend = (
            max_risk >= float(self.config["recommend_risk"])
            or min_clearance <= float(self.config["recommend_clearance"])
        )
        warning = (
            max_risk >= float(self.config["warning_risk"])
            or min_clearance <= float(self.config["warning_clearance"])
        )

        if emergency:
            level, reason = 3, "emergency_collision_risk"
            scale = float(self.config["emergency_scale"])
        elif recommend:
            level, reason = 2, "cloud_slowdown_recommended"
            scale = float(self.config["recommend_scale"])
        elif warning:
            level, reason = 1, "risk_warning"
            scale = float(self.config["warning_scale"])
        else:
            level, reason, scale = 0, "safe", 1.0

        return RiskReport(
            level=level,
            max_risk=max_risk,
            min_clearance=min_clearance,
            critical_track_id=critical_track_id,
            critical_label=critical_label,
            critical_step=critical_step,
            reason=reason,
            speed_scale=scale,
            details=details,
        )

    def filter_waypoints(
        self,
        ego_waypoints: np.ndarray,
        predictions: Sequence[TrajectoryPrediction],
    ) -> Tuple[np.ndarray, RiskReport]:
        waypoints = np.asarray(ego_waypoints, dtype=np.float32)
        report = self.assess(waypoints, predictions)
        safe_waypoints = waypoints * float(report.speed_scale)
        return safe_waypoints, report
