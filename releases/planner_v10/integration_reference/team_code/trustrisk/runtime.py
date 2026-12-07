from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .fusion import DynamicTrustFusion
from .oracle import predict_carla_actors
from .risk_guard import RiskGuard
from .tracker import TrackManager
from .types import RiskReport, TrajectoryPrediction


class TrustRiskRuntime:
    """Drop-in runtime used between CoDriving planner and V2X_Controller."""

    def __init__(self, config: Dict[str, object] = None) -> None:
        config = config or {}
        self.mode = str(config.get("mode", "perception"))
        self.horizon_steps = int(config.get("horizon_steps", 10))
        self.future_dt = float(config.get("future_dt", 0.2))
        self.tracker = TrackManager(
            match_gate_m=float(config.get("match_gate_m", 4.0)),
            max_misses=int(config.get("max_misses", 8)),
        )
        self.guard = RiskGuard(config.get("risk", {}))  # type: ignore[arg-type]
        self.fusion = DynamicTrustFusion()

    def reset(self) -> None:
        self.tracker.reset()

    def predictions_from_perception(
        self,
        boxes: Sequence[np.ndarray],
        scores: Sequence[float],
        labels: Sequence[int],
        ego_transform: object,
        timestamp: float,
    ) -> List[TrajectoryPrediction]:
        return self.tracker.update(
            boxes=boxes,
            scores=scores,
            labels=labels,
            ego_transform=ego_transform,
            timestamp=timestamp,
            horizon_steps=self.horizon_steps,
            future_dt=self.future_dt,
        )

    def predictions_from_oracle(self, ego_actor: object) -> List[TrajectoryPrediction]:
        return predict_carla_actors(
            ego_actor,
            horizon_steps=self.horizon_steps,
            future_dt=self.future_dt,
        )

    def get_predictions(
        self,
        ego_actor: object,
        timestamp: float,
        boxes: Sequence[np.ndarray] = (),
        scores: Sequence[float] = (),
        labels: Sequence[int] = (),
    ) -> List[TrajectoryPrediction]:
        if self.mode == "oracle":
            return self.predictions_from_oracle(ego_actor)
        if ego_actor is None:
            return []
        return self.predictions_from_perception(
            boxes, scores, labels, ego_actor.get_transform(), timestamp
        )

    def filter_waypoints(
        self,
        waypoints: np.ndarray,
        predictions: Sequence[TrajectoryPrediction],
    ) -> Tuple[np.ndarray, RiskReport]:
        return self.guard.filter_waypoints(waypoints, predictions)
