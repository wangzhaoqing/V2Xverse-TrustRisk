from __future__ import division, print_function

"""Transparent vehicle/RSU fusion baseline.

This is intentionally a baseline, not the proposed research contribution.  It
exists so experiments can compare vehicle-only, RSU-only and a documented
confidence/uncertainty weighted fusion before a learned trust model is added.
"""

import math

import numpy as np

try:
    from .research_contracts import ActorPrediction, PredictionSet, TrustEstimate
except (ImportError, ValueError):
    from research_contracts import ActorPrediction, PredictionSet, TrustEstimate


def _quality(prediction, source_reliability):
    confidence = min(max(float(prediction.confidence), 0.0), 1.0)
    uncertainty = max(float(prediction.uncertainty), 0.0)
    return max(1e-6, float(source_reliability) * max(confidence, 1e-3) /
               (1.0 + uncertainty))


def _single_source(prediction, label):
    copied = prediction.copy_with(source="fused_single:" + label)
    estimate = TrustEstimate(
        actor_id=prediction.actor_id,
        vehicle_weight=1.0 if label == "vehicle" else 0.0,
        rsu_weight=1.0 if label == "rsu" else 0.0,
        reason="single_source_" + label,
    )
    return copied, estimate


def fuse_vehicle_rsu(vehicle_set, rsu_set, vehicle_reliability=1.0,
                     rsu_reliability=1.0):
    """Fuse matched actors and return ``(PredictionSet, TrustEstimate list)``."""
    vehicle_set = vehicle_set or PredictionSet("vehicle", [])
    rsu_set = rsu_set or PredictionSet("rsu", [])
    vehicle = vehicle_set.by_actor_id()
    rsu = rsu_set.by_actor_id()
    fused = []
    estimates = []

    actor_ids = sorted(set(vehicle) | set(rsu), key=lambda value: str(value))
    for actor_id in actor_ids:
        left = vehicle.get(actor_id)
        right = rsu.get(actor_id)
        if left is None:
            item, estimate = _single_source(right, "rsu")
        elif right is None:
            item, estimate = _single_source(left, "vehicle")
        else:
            left_path = left.selected_positions()
            right_path = right.selected_positions()
            count = min(left_path.shape[0], right_path.shape[0])
            if count < 1:
                raise ValueError("matched predictions must contain at least one point")
            left_path = left_path[:count]
            right_path = right_path[:count]
            distances = np.linalg.norm(left_path - right_path, axis=1)
            mean_disagreement = float(np.mean(distances))
            final_disagreement = float(distances[-1])

            left_quality = _quality(left, vehicle_reliability)
            right_quality = _quality(right, rsu_reliability)
            total = left_quality + right_quality
            vehicle_weight = left_quality / total
            rsu_weight = right_quality / total
            positions = vehicle_weight * left_path + rsu_weight * right_path
            confidence = min(max(
                vehicle_weight * left.confidence + rsu_weight * right.confidence,
                0.0), 1.0)
            uncertainty = (
                vehicle_weight * max(left.uncertainty, 0.0) +
                rsu_weight * max(right.uncertainty, 0.0) +
                math.sqrt(float(np.mean(distances ** 2))))
            current_position = None
            if left.current_position is not None and right.current_position is not None:
                current_position = (
                    vehicle_weight * left.current_position +
                    rsu_weight * right.current_position)
            elif left.current_position is not None:
                current_position = left.current_position
            elif right.current_position is not None:
                current_position = right.current_position

            item = ActorPrediction(
                actor_id=actor_id,
                actor_type=(right.actor_type if right.actor_type != "unknown"
                            else left.actor_type),
                positions=positions,
                confidence=confidence,
                uncertainty=uncertainty,
                source="naive_vehicle_rsu_fusion",
                current_position=current_position,
                metadata={
                    "vehicle_source": left.source,
                    "rsu_source": right.source,
                    "vehicle_weight": vehicle_weight,
                    "rsu_weight": rsu_weight,
                },
            )
            estimate = TrustEstimate(
                actor_id=actor_id,
                vehicle_weight=vehicle_weight,
                rsu_weight=rsu_weight,
                mean_disagreement=mean_disagreement,
                final_disagreement=final_disagreement,
                confidence_gap=abs(left.confidence - right.confidence),
                reason="confidence_uncertainty_weighted_baseline",
            )
        fused.append(item)
        estimates.append(estimate)

    timestamp = (rsu_set.timestamp if rsu_set.timestamp is not None
                 else vehicle_set.timestamp)
    return PredictionSet(
        source="naive_vehicle_rsu_fusion",
        timestamp=timestamp,
        predictions=fused,
        metadata={
            "baseline_only": True,
            "vehicle_reliability": float(vehicle_reliability),
            "rsu_reliability": float(rsu_reliability),
        },
    ), estimates

