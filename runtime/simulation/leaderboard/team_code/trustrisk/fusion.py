from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import TrajectoryPrediction


class DynamicTrustFusion:
    """Result-level vehicle/road prediction fusion.

    Consistent modes are precision-weighted. Conflicting modes that intersect the
    ego path are both retained, implementing hazardous-mode union.
    """

    def __init__(
        self,
        match_gate_m: float = 4.0,
        conflict_threshold_m: float = 2.0,
        hazard_distance_m: float = 2.5,
    ) -> None:
        self.match_gate_m = float(match_gate_m)
        self.conflict_threshold_m = float(conflict_threshold_m)
        self.hazard_distance_m = float(hazard_distance_m)

    @staticmethod
    def source_trust(pred: TrajectoryPrediction, quality: Optional[Dict[str, float]]) -> float:
        quality = quality or {}
        latency_s = max(float(quality.get("latency_s", 0.0)), 0.0)
        pose_std_m = max(float(quality.get("pose_std_m", 0.0)), 0.0)
        occlusion = float(np.clip(quality.get("occlusion", 0.0), 0.0, 1.0))
        recent_error_m = max(float(quality.get("recent_error_m", 0.0)), 0.0)
        trust = pred.confidence
        trust *= np.exp(-1.5 * latency_s)
        trust *= np.exp(-0.35 * pose_std_m)
        trust *= (1.0 - 0.55 * occlusion)
        trust *= np.exp(-0.25 * recent_error_m)
        return float(np.clip(trust, 1e-3, 1.0))

    def _is_hazardous(self, pred: TrajectoryPrediction, ego_waypoints: np.ndarray) -> bool:
        n = min(len(pred.positions), len(ego_waypoints))
        if n == 0:
            return False
        distances = np.linalg.norm(pred.positions[:n] - ego_waypoints[:n], axis=1)
        return bool(float(np.min(distances)) < self.hazard_distance_m)

    def _match(
        self,
        vehicle: Sequence[TrajectoryPrediction],
        road: Sequence[TrajectoryPrediction],
    ) -> List[Tuple[Optional[TrajectoryPrediction], Optional[TrajectoryPrediction]]]:
        pairs: List[Tuple[Optional[TrajectoryPrediction], Optional[TrajectoryPrediction]]] = []
        unused = set(range(len(road)))
        for vp in vehicle:
            candidates = []
            for j in unused:
                rp = road[j]
                if rp.label != vp.label:
                    continue
                dist = float(np.linalg.norm(vp.positions[0] - rp.positions[0]))
                if dist <= self.match_gate_m:
                    candidates.append((dist, j))
            if candidates:
                _, j = min(candidates, key=lambda x: x[0])
                unused.remove(j)
                pairs.append((vp, road[j]))
            else:
                pairs.append((vp, None))
        for j in sorted(unused):
            pairs.append((None, road[j]))
        return pairs

    def fuse(
        self,
        vehicle_predictions: Sequence[TrajectoryPrediction],
        road_predictions: Sequence[TrajectoryPrediction],
        ego_waypoints: np.ndarray,
        vehicle_quality: Optional[Dict[str, float]] = None,
        road_quality: Optional[Dict[str, float]] = None,
    ) -> List[TrajectoryPrediction]:
        ego_waypoints = np.asarray(ego_waypoints, dtype=np.float32)
        outputs: List[TrajectoryPrediction] = []
        for vp, rp in self._match(vehicle_predictions, road_predictions):
            if vp is None and rp is not None:
                rp.confidence *= self.source_trust(rp, road_quality)
                outputs.append(rp)
                continue
            if rp is None and vp is not None:
                vp.confidence *= self.source_trust(vp, vehicle_quality)
                outputs.append(vp)
                continue
            assert vp is not None and rp is not None
            n = min(len(vp.positions), len(rp.positions))
            mean_disagreement = float(np.mean(np.linalg.norm(vp.positions[:n] - rp.positions[:n], axis=1)))
            tv = self.source_trust(vp, vehicle_quality)
            tr = self.source_trust(rp, road_quality)

            if mean_disagreement > self.conflict_threshold_m:
                # Never average away a low-probability but dangerous mode.
                if self._is_hazardous(vp, ego_waypoints) or self._is_hazardous(rp, ego_waypoints):
                    vp.metadata["fusion"] = "hazardous_mode_union"
                    rp.metadata["fusion"] = "hazardous_mode_union"
                    vp.confidence *= tv
                    rp.confidence *= tr
                    outputs.extend([vp, rp])
                else:
                    selected = vp if tv >= tr else rp
                    selected.metadata["fusion"] = "conflict_select_higher_trust"
                    selected.confidence *= max(tv, tr)
                    outputs.append(selected)
                continue

            weight_v = tv / (tv + tr)
            weight_r = 1.0 - weight_v
            positions = weight_v * vp.positions[:n] + weight_r * rp.positions[:n]
            disagreement = np.linalg.norm(vp.positions[:n] - rp.positions[:n], axis=1)
            sigma = np.sqrt(
                weight_v * np.square(vp.sigma[:n])
                + weight_r * np.square(rp.sigma[:n])
                + weight_v * weight_r * np.square(disagreement)
            )
            outputs.append(
                TrajectoryPrediction(
                    track_id=vp.track_id,
                    label=vp.label,
                    positions=positions,
                    confidence=float(np.clip(tv + tr - tv * tr, 0.0, 1.0)),
                    sigma=sigma,
                    source="vehicle_road_fused",
                    metadata={
                        "fusion": "precision_weighted",
                        "vehicle_trust": tv,
                        "road_trust": tr,
                        "mean_disagreement_m": mean_disagreement,
                    },
                )
            )
        return outputs
