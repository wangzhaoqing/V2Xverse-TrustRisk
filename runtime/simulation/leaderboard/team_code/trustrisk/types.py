from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class TrajectoryPrediction:
    """A single future trajectory hypothesis in the current ego frame.

    Coordinate convention follows V2Xverse planning output:
    x = lateral/right, y = longitudinal/forward, unit = metre.
    """

    track_id: int
    label: int
    positions: np.ndarray  # [T, 2]
    confidence: float
    sigma: np.ndarray  # [T], isotropic position std in metres
    source: str = "perception"
    age: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float32)
        self.sigma = np.asarray(self.sigma, dtype=np.float32).reshape(-1)
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError("positions must have shape [T, 2]")
        if self.sigma.shape[0] != self.positions.shape[0]:
            raise ValueError("sigma length must equal trajectory length")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))


@dataclass
class RiskReport:
    level: int
    max_risk: float
    min_clearance: float
    critical_track_id: int = -1
    critical_label: int = -1
    critical_step: int = -1
    reason: str = "safe"
    speed_scale: float = 1.0
    details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": int(self.level),
            "max_risk": float(self.max_risk),
            "min_clearance": float(self.min_clearance),
            "critical_track_id": int(self.critical_track_id),
            "critical_label": int(self.critical_label),
            "critical_step": int(self.critical_step),
            "reason": str(self.reason),
            "speed_scale": float(self.speed_scale),
            "details": self.details,
        }
