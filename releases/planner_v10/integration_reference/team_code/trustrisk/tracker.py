from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .geometry import bbox_center_radius, local_to_world, world_to_local
from .types import TrajectoryPrediction


def _cross_2d(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _ordered_polygon(points: np.ndarray) -> np.ndarray:
    """Return a convex BEV polygon in counter-clockwise order."""
    polygon = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(polygon) < 3:
        return polygon
    center = polygon.mean(axis=0)
    angles = np.arctan2(polygon[:, 1] - center[1], polygon[:, 0] - center[0])
    polygon = polygon[np.argsort(angles)]
    if _signed_polygon_area(polygon) < 0.0:
        polygon = polygon[::-1]
    return polygon


def _signed_polygon_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x_values = polygon[:, 0]
    y_values = polygon[:, 1]
    return 0.5 * float(
        np.dot(x_values, np.roll(y_values, -1))
        - np.dot(y_values, np.roll(x_values, -1)))


def _polygon_area(polygon: np.ndarray) -> float:
    return abs(_signed_polygon_area(np.asarray(polygon, dtype=np.float32)))


def _line_intersection(
    start: np.ndarray,
    end: np.ndarray,
    clip_start: np.ndarray,
    clip_end: np.ndarray,
) -> np.ndarray:
    segment = end - start
    clip_edge = clip_end - clip_start
    denominator = _cross_2d(segment, clip_edge)
    if abs(denominator) <= 1e-8:
        return end.copy()
    fraction = _cross_2d(clip_start - start, clip_edge) / denominator
    return start + float(fraction) * segment


def _convex_intersection(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman intersection for two convex CCW polygons."""
    output = [point.copy() for point in _ordered_polygon(subject)]
    clip_polygon = _ordered_polygon(clip)
    if len(output) < 3 or len(clip_polygon) < 3:
        return np.empty((0, 2), dtype=np.float32)
    for index, clip_start in enumerate(clip_polygon):
        clip_end = clip_polygon[(index + 1) % len(clip_polygon)]
        input_points = output
        output = []
        if not input_points:
            break
        start = input_points[-1]
        start_inside = _cross_2d(
            clip_end - clip_start, start - clip_start) >= -1e-7
        for end in input_points:
            end_inside = _cross_2d(
                clip_end - clip_start, end - clip_start) >= -1e-7
            if end_inside:
                if not start_inside:
                    output.append(_line_intersection(
                        start, end, clip_start, clip_end))
                output.append(end.copy())
            elif start_inside:
                output.append(_line_intersection(
                    start, end, clip_start, clip_end))
            start = end
            start_inside = end_inside
    if not output:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(output, dtype=np.float32)


def _polygon_overlap(
    first: np.ndarray, second: np.ndarray
) -> Tuple[float, float]:
    """Return (IoU, intersection-over-minimum-area) for BEV polygons."""
    first = _ordered_polygon(first)
    second = _ordered_polygon(second)
    first_area = _polygon_area(first)
    second_area = _polygon_area(second)
    if first_area <= 1e-6 or second_area <= 1e-6:
        return 0.0, 0.0
    intersection_area = _polygon_area(_convex_intersection(first, second))
    intersection_area = min(intersection_area, first_area, second_area)
    union_area = first_area + second_area - intersection_area
    iou = intersection_area / union_area if union_area > 1e-6 else 0.0
    iom = intersection_area / min(first_area, second_area)
    return float(max(0.0, min(1.0, iou))), float(max(0.0, min(1.0, iom)))


@dataclass
class _Detection:
    world_pos: np.ndarray
    world_polygon: np.ndarray
    score: float
    label: int
    radius: float
    footprint: Tuple[float, float, float]
    label_scores: Dict[int, float] = field(default_factory=dict)
    fusion_min_iou: float = 1.0
    fusion_min_iom: float = 1.0


@dataclass
class _Track:
    track_id: int
    label: int
    world_pos: np.ndarray
    world_polygon: np.ndarray
    world_vel: np.ndarray
    score: float
    radius: float
    footprint: Tuple[float, float, float]
    last_time: float
    hits: int = 1
    misses: int = 0
    label_evidence: Dict[int, float] = field(default_factory=dict)
    pending_label: int = -1
    pending_label_hits: int = 0
    label_switches: int = 0
    last_observed_labels: Tuple[int, ...] = field(default_factory=tuple)
    last_association: str = "new"
    last_association_distance: float = 0.0
    last_footprint_ratio: float = 1.0
    last_overlap_iou: float = 1.0
    last_overlap_iom: float = 1.0
    last_fusion_min_iou: float = 1.0
    last_fusion_min_iom: float = 1.0


class TrackManager:
    """World-frame tracker with physical identity separated from class label.

    The V2Xverse multiclass head can emit nearly coincident boxes under more
    than one class, and its winning class can change between adjacent frames.
    A class-strict association turns that classification jitter into several
    persistent physical actors. This tracker first suppresses only
    BEV-overlapping cross-class detections, then permits a conservative
    cross-class temporal association while keeping the committed class behind
    a short hysteresis gate. Unlike the v2 candidate, physical identity is not
    rejected merely because two class heads regress different box dimensions.

    Same-class association, velocity estimation, stale-track lifetime and
    trajectory prediction retain the original prototype semantics.
    """

    def __init__(
        self,
        match_gate_m: float = 4.0,
        max_misses: int = 8,
        velocity_momentum: float = 0.65,
        duplicate_center_gate_m: float = 0.55,
        duplicate_iou_gate: float = 0.15,
        duplicate_iom_gate: float = 0.55,
        cross_label_gate_m: float = 0.70,
        cross_label_iou_gate: float = 0.15,
        cross_label_iom_gate: float = 0.50,
        cross_label_ambiguity_margin_m: float = 0.10,
        label_switch_hits: int = 3,
        label_evidence_decay: float = 0.85,
        label_switch_margin: float = 1.20,
    ) -> None:
        self.match_gate_m = float(match_gate_m)
        self.max_misses = int(max_misses)
        self.velocity_momentum = float(velocity_momentum)
        self.duplicate_center_gate_m = float(duplicate_center_gate_m)
        self.duplicate_iou_gate = float(duplicate_iou_gate)
        self.duplicate_iom_gate = float(duplicate_iom_gate)
        self.cross_label_gate_m = float(cross_label_gate_m)
        self.cross_label_iou_gate = float(cross_label_iou_gate)
        self.cross_label_iom_gate = float(cross_label_iom_gate)
        self.cross_label_ambiguity_margin_m = float(cross_label_ambiguity_margin_m)
        self.label_switch_hits = int(label_switch_hits)
        self.label_evidence_decay = float(label_evidence_decay)
        self.label_switch_margin = float(label_switch_margin)
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1
        self.last_diagnostics: Dict[str, object] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.last_diagnostics = {}

    @staticmethod
    def _footprint_dims(box: np.ndarray) -> Tuple[float, float, float]:
        """Return rotation-invariant short/long/height box dimensions."""
        corners = np.asarray(box, dtype=np.float32)
        planar = corners[:4, :2]
        centered = planar - planar.mean(axis=0, keepdims=True)
        covariance = np.matmul(centered.T, centered) / max(len(planar), 1)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
        planar_dims = sorted(float(2.0 * np.sqrt(value)) for value in eigenvalues)
        height = 0.0
        if corners.shape[1] >= 3:
            height = float(np.max(corners[:, 2]) - np.min(corners[:, 2]))
        return (planar_dims[0], planar_dims[1], height)

    @staticmethod
    def _footprint_ratio(
        first: Tuple[float, float, float],
        second: Tuple[float, float, float],
    ) -> float:
        ratios = []
        for left, right in zip(first, second):
            if left <= 1e-3 or right <= 1e-3:
                continue
            ratios.append(max(float(left), float(right)) /
                          max(min(float(left), float(right)), 1e-3))
        worst = max(ratios) if ratios else float("inf")
        return worst

    def _fuse_cross_class_duplicates(
        self, detections: Sequence[_Detection]
    ) -> Tuple[List[_Detection], int]:
        fused: List[_Detection] = []
        suppressed = 0
        for detection in sorted(detections, key=lambda item: item.score, reverse=True):
            best_index = None
            best_distance = float("inf")
            best_iou = -1.0
            best_iom = -1.0
            for index, current in enumerate(fused):
                # Per-class NMS remains authoritative for equal-class boxes.
                if detection.label in current.label_scores:
                    continue
                distance = float(np.linalg.norm(detection.world_pos - current.world_pos))
                overlap_iou, overlap_iom = _polygon_overlap(
                    detection.world_polygon, current.world_polygon)
                if (distance <= self.duplicate_center_gate_m and
                        overlap_iou >= self.duplicate_iou_gate and
                        overlap_iom >= self.duplicate_iom_gate and
                        (overlap_iom > best_iom or
                         (overlap_iom == best_iom and distance < best_distance))):
                    best_index = index
                    best_distance = distance
                    best_iou = overlap_iou
                    best_iom = overlap_iom
            if best_index is None:
                detection.label_scores = {int(detection.label): float(detection.score)}
                fused.append(detection)
                continue
            current = fused[best_index]
            current.label_scores[int(detection.label)] = max(
                float(detection.score),
                current.label_scores.get(int(detection.label), 0.0),
            )
            current.fusion_min_iou = min(
                float(current.fusion_min_iou), float(detection.fusion_min_iou),
                float(best_iou))
            current.fusion_min_iom = min(
                float(current.fusion_min_iom), float(detection.fusion_min_iom),
                float(best_iom))
            # Preserve the larger observed footprint for collision safety.
            current.radius = max(float(current.radius), float(detection.radius))
            if _polygon_area(detection.world_polygon) > _polygon_area(current.world_polygon):
                current.world_polygon = detection.world_polygon
                current.footprint = detection.footprint
            suppressed += 1
        for detection in fused:
            detection.label, detection.score = max(
                detection.label_scores.items(), key=lambda item: item[1])
        return fused, suppressed

    def _update_track_label(self, track: _Track, detection: _Detection) -> bool:
        for label in list(track.label_evidence):
            track.label_evidence[label] *= self.label_evidence_decay
            if track.label_evidence[label] < 1e-4:
                del track.label_evidence[label]
        for label, score in detection.label_scores.items():
            track.label_evidence[int(label)] = (
                track.label_evidence.get(int(label), 0.0) + float(score)
            )

        observed_label = int(detection.label)
        track.last_observed_labels = tuple(sorted(int(v) for v in detection.label_scores))
        if observed_label == track.label:
            track.pending_label = -1
            track.pending_label_hits = 0
            return False
        if track.pending_label == observed_label:
            track.pending_label_hits += 1
        else:
            track.pending_label = observed_label
            track.pending_label_hits = 1

        current_evidence = track.label_evidence.get(track.label, 0.0)
        new_evidence = track.label_evidence.get(observed_label, 0.0)
        if (track.pending_label_hits >= self.label_switch_hits and
                new_evidence >= self.label_switch_margin * max(current_evidence, 1e-6)):
            track.label = observed_label
            track.pending_label = -1
            track.pending_label_hits = 0
            track.label_switches += 1
            return True
        return False

    def update(
        self,
        boxes: Sequence[np.ndarray],
        scores: Sequence[float],
        labels: Sequence[int],
        ego_transform: object,
        timestamp: float,
        horizon_steps: int = 10,
        future_dt: float = 0.2,
    ) -> List[TrajectoryPrediction]:
        timestamp = float(timestamp)
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError("boxes, scores and labels must have equal length")

        raw_detections: List[_Detection] = []
        for box, score, label in zip(boxes, scores, labels):
            box_array = np.asarray(box)
            center_local, radius = bbox_center_radius(box_array)
            world_polygon = _ordered_polygon(np.stack([
                local_to_world(point, ego_transform)
                for point in np.asarray(box_array[:4, :2], dtype=np.float32)
            ], axis=0))
            raw_detections.append(_Detection(
                world_pos=local_to_world(center_local, ego_transform),
                world_polygon=world_polygon,
                score=float(score),
                label=int(label),
                radius=float(radius),
                footprint=self._footprint_dims(box_array),
            ))
        detections, suppressed = self._fuse_cross_class_duplicates(raw_detections)

        unmatched_tracks = set(self._tracks.keys())
        unmatched_detections = set(range(len(detections)))
        assignments: List[Tuple[int, int, str, float, float, float, float]] = []

        # Preserve the original same-class greedy association exactly and
        # complete it before any class-changing observation can claim a track.
        detection_order = sorted(
            range(len(detections)), key=lambda i: detections[i].score, reverse=True)
        for det_idx in detection_order:
            detection = detections[det_idx]
            candidates = []
            for track_id in unmatched_tracks:
                track = self._tracks[track_id]
                # A fused detection may contain the committed class even when
                # another head has the highest score in this frame.
                if track.label not in detection.label_scores:
                    continue
                dt = max(timestamp - track.last_time, 0.0)
                predicted_pos = track.world_pos + track.world_vel * dt
                distance = float(np.linalg.norm(detection.world_pos - predicted_pos))
                if distance <= self.match_gate_m:
                    candidates.append((distance, track_id))
            if candidates:
                distance, best_track_id = min(candidates, key=lambda item: item[0])
                assignments.append((
                    det_idx, best_track_id, "same_label", distance, 1.0, 1.0, 1.0))
                unmatched_tracks.remove(best_track_id)
                unmatched_detections.remove(det_idx)

        # Cross-class association is a conservative recovery path, not a
        # competing matcher. It requires consecutive observation, physical
        # BEV overlap and a reciprocal, unambiguous nearest neighbour.
        cross_candidates_by_detection = {}
        cross_candidates_by_track = {}
        cross_pair_candidates = 0
        cross_rejected_stale = 0
        cross_rejected_geometry = 0
        cross_rejected_distance = 0
        cross_skipped_same_label_context = 0
        for det_idx in sorted(unmatched_detections):
            detection = detections[det_idx]
            has_same_label_context = False
            for track in self._tracks.values():
                if track.label not in detection.label_scores:
                    continue
                dt = max(timestamp - track.last_time, 0.0)
                predicted_pos = track.world_pos + track.world_vel * dt
                if float(np.linalg.norm(detection.world_pos - predicted_pos)) <= self.match_gate_m:
                    has_same_label_context = True
                    break
            if has_same_label_context:
                cross_skipped_same_label_context += 1
                continue
            for track_id in sorted(unmatched_tracks):
                track = self._tracks[track_id]
                if track.label == detection.label:
                    continue
                if track.misses != 0:
                    cross_rejected_stale += 1
                    continue
                dt = max(timestamp - track.last_time, 0.0)
                predicted_pos = track.world_pos + track.world_vel * dt
                distance = float(np.linalg.norm(detection.world_pos - predicted_pos))
                if distance > self.cross_label_gate_m:
                    cross_rejected_distance += 1
                    continue
                predicted_polygon = (
                    track.world_polygon + track.world_vel[None, :] * dt)
                overlap_iou, overlap_iom = _polygon_overlap(
                    predicted_polygon, detection.world_polygon)
                if (overlap_iou < self.cross_label_iou_gate or
                        overlap_iom < self.cross_label_iom_gate):
                    cross_rejected_geometry += 1
                    continue
                footprint_ratio = self._footprint_ratio(
                    track.footprint, detection.footprint)
                candidate = (
                    distance, track_id, footprint_ratio, overlap_iou, overlap_iom)
                cross_candidates_by_detection.setdefault(det_idx, []).append(candidate)
                cross_candidates_by_track.setdefault(track_id, []).append(
                    (distance, det_idx, footprint_ratio, overlap_iou, overlap_iom))
                cross_pair_candidates += 1

        cross_rejected_ambiguous = 0
        for det_idx in sorted(
                unmatched_detections, key=lambda index: detections[index].score, reverse=True):
            candidates = sorted(cross_candidates_by_detection.get(det_idx, []))
            if not candidates:
                continue
            distance, track_id, footprint_ratio, overlap_iou, overlap_iom = candidates[0]
            track_candidates = sorted(cross_candidates_by_track.get(track_id, []))
            reciprocal = bool(track_candidates and track_candidates[0][1] == det_idx)
            detection_clear = (
                len(candidates) == 1 or
                candidates[1][0] - distance >= self.cross_label_ambiguity_margin_m)
            track_clear = (
                len(track_candidates) == 1 or
                track_candidates[1][0] - distance >= self.cross_label_ambiguity_margin_m)
            if not (reciprocal and detection_clear and track_clear):
                cross_rejected_ambiguous += 1
                continue
            if track_id not in unmatched_tracks:
                continue
            assignments.append((
                det_idx, track_id, "cross_label", distance, footprint_ratio,
                overlap_iou, overlap_iom))
            unmatched_tracks.remove(track_id)
            unmatched_detections.remove(det_idx)

        assigned_detections = set()
        cross_label_assignments = 0
        label_switches = 0
        for (det_idx, track_id, association, association_distance,
             footprint_ratio, overlap_iou, overlap_iom) in assignments:
            assigned_detections.add(det_idx)
            detection = detections[det_idx]
            track = self._tracks[track_id]
            dt = max(timestamp - track.last_time, 1e-3)
            measured_vel = (detection.world_pos - track.world_pos) / dt
            # Reject occasional ID-switch velocity spikes.
            speed = float(np.linalg.norm(measured_vel))
            if speed > 35.0:
                measured_vel *= 35.0 / max(speed, 1e-6)
            track.world_vel = (
                self.velocity_momentum * track.world_vel
                + (1.0 - self.velocity_momentum) * measured_vel
            )
            track.world_pos = detection.world_pos
            track.world_polygon = detection.world_polygon
            track.score = detection.score
            # Keep the conservative footprint of this fused frame, but do not
            # permanently retain a one-frame oversized box.
            track.radius = float(detection.radius)
            track.footprint = detection.footprint
            track.last_time = timestamp
            track.hits += 1
            track.misses = 0
            track.last_association = association
            track.last_association_distance = float(association_distance)
            track.last_footprint_ratio = float(footprint_ratio)
            track.last_overlap_iou = float(overlap_iou)
            track.last_overlap_iom = float(overlap_iom)
            track.last_fusion_min_iou = float(detection.fusion_min_iou)
            track.last_fusion_min_iom = float(detection.fusion_min_iom)
            if association == "cross_label":
                cross_label_assignments += 1
            if self._update_track_label(track, detection):
                label_switches += 1

        new_tracks = 0
        for det_idx, detection in enumerate(detections):
            if det_idx in assigned_detections:
                continue
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _Track(
                track_id=track_id,
                label=detection.label,
                world_pos=detection.world_pos,
                world_polygon=detection.world_polygon,
                world_vel=np.zeros(2, dtype=np.float32),
                score=detection.score,
                radius=detection.radius,
                footprint=detection.footprint,
                last_time=timestamp,
                label_evidence=dict(detection.label_scores),
                last_observed_labels=tuple(sorted(detection.label_scores)),
                last_fusion_min_iou=float(detection.fusion_min_iou),
                last_fusion_min_iom=float(detection.fusion_min_iom),
            )
            new_tracks += 1

        for track_id in list(unmatched_tracks):
            track = self._tracks[track_id]
            track.misses += 1
            track.last_association = "coast"
            track.last_association_distance = 0.0
            track.last_footprint_ratio = 1.0
            track.last_overlap_iou = 0.0
            track.last_overlap_iom = 0.0
            if track.misses > self.max_misses:
                del self._tracks[track_id]

        self.last_diagnostics = {
            "timestamp": timestamp,
            "raw_detection_count": len(raw_detections),
            "fused_detection_count": len(detections),
            "cross_class_duplicates_suppressed": suppressed,
            "cross_label_assignments": cross_label_assignments,
            "cross_pair_candidates": cross_pair_candidates,
            "cross_rejected_stale_pairs": cross_rejected_stale,
            "cross_rejected_geometry_pairs": cross_rejected_geometry,
            "cross_rejected_distance_pairs": cross_rejected_distance,
            "cross_rejected_ambiguous": cross_rejected_ambiguous,
            "cross_skipped_same_label_context": cross_skipped_same_label_context,
            "label_switches": label_switches,
            "new_tracks": new_tracks,
            "active_tracks": len(self._tracks),
            "duplicate_iou_gate": self.duplicate_iou_gate,
            "duplicate_iom_gate": self.duplicate_iom_gate,
            "cross_label_iou_gate": self.cross_label_iou_gate,
            "cross_label_iom_gate": self.cross_label_iom_gate,
        }
        return self.predict(ego_transform, timestamp, horizon_steps, future_dt)

    def predict(
        self,
        ego_transform: object,
        timestamp: float,
        horizon_steps: int,
        future_dt: float,
    ) -> List[TrajectoryPrediction]:
        outputs: List[TrajectoryPrediction] = []
        future_times = (np.arange(horizon_steps, dtype=np.float32) + 1.0) * float(future_dt)
        for track in self._tracks.values():
            age = max(float(timestamp) - track.last_time, 0.0)
            base_world = track.world_pos + track.world_vel * age
            world_positions = base_world[None, :] + future_times[:, None] * track.world_vel[None, :]
            local_positions = np.stack(
                [world_to_local(p, ego_transform) for p in world_positions], axis=0
            )
            # More uncertainty for young, stale, and fast tracks.
            speed = float(np.linalg.norm(track.world_vel))
            base_sigma = 0.45 + 0.20 * min(track.misses, 5) + (0.25 if track.hits < 3 else 0.0)
            sigma = base_sigma + future_times * (0.15 + 0.015 * speed)
            confidence = track.score * np.exp(-0.25 * age) * min(1.0, 0.5 + 0.15 * track.hits)
            evidence_total = max(sum(track.label_evidence.values()), 1e-6)
            normalized_evidence = {
                str(label): float(value / evidence_total)
                for label, value in sorted(track.label_evidence.items())
            }
            outputs.append(
                TrajectoryPrediction(
                    track_id=track.track_id,
                    label=track.label,
                    positions=local_positions,
                    confidence=float(confidence),
                    sigma=sigma,
                    source="perception_cv",
                    age=age,
                    metadata={
                        "radius": float(track.radius),
                        "speed": speed,
                        "observed_labels": list(track.last_observed_labels),
                        "label_evidence": normalized_evidence,
                        "pending_label": (
                            None if track.pending_label < 0 else int(track.pending_label)),
                        "pending_label_hits": int(track.pending_label_hits),
                        "label_switches": int(track.label_switches),
                        "association": track.last_association,
                        "association_distance": float(track.last_association_distance),
                        "footprint_ratio": float(track.last_footprint_ratio),
                        "association_overlap_iou": float(track.last_overlap_iou),
                        "association_overlap_iom": float(track.last_overlap_iom),
                        "fusion_min_iou": float(track.last_fusion_min_iou),
                        "fusion_min_iom": float(track.last_fusion_min_iom),
                        "footprint": [float(value) for value in track.footprint],
                    },
                )
            )
        return outputs
