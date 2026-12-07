from __future__ import division, print_function

"""Opt-in, control-isolated vehicle/RSU/fusion prediction probe.

The probe is disabled unless MONTH3_PRED_PATH is set.  It performs sparse
single-source perception inference, maintains independent constant-velocity
track banks, and writes JSONL for offline evaluation.  Its outputs are never
returned to the planner or controller.
"""

import json
import math
import os
from pathlib import Path

import numpy as np


CLASS_LABELS = (0, 1, 3)


def _json_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except Exception:
            pass
    if hasattr(value, "detach"):
        try:
            value = value.detach().cpu()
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


def _timestamp_seconds(timestamp, step):
    if hasattr(timestamp, "elapsed_seconds"):
        return float(timestamp.elapsed_seconds)
    if timestamp is None:
        return float(step) * 0.05
    return float(timestamp)


def _measurement(source_raw):
    if not isinstance(source_raw, dict):
        return {}
    value = source_raw.get("measurements", {})
    return value if isinstance(value, dict) else {}


def _source_pose(measurement):
    """Return LiDAR world pose using the V2Xverse compass convention.

    theta is a compass-style radian angle; V2Xverse's existing box conversion
    uses pi/2-theta.  The same convention is recorded explicitly in JSONL.
    """
    x = measurement.get("lidar_pose_x", measurement.get("x"))
    y = measurement.get("lidar_pose_y", measurement.get("y"))
    theta = measurement.get("theta")
    if x is None or y is None or theta is None:
        return None
    values = (float(x), float(y), float(theta))
    if not all(math.isfinite(item) for item in values):
        return None
    return values


def _local_right_forward_to_world(local_xy, pose):
    """Match pnp_infer_action_e2e.transform_2d_points exactly.

    PnP stores planar coordinates as [CARLA-y, CARLA-x] while its detector
    boxes are converted from [forward, right] to [right, forward].  The
    returned value below is restored to CARLA's ordinary [x, y] world order.
    """
    right, forward = float(local_xy[0]), float(local_xy[1])
    x0, y0, theta = pose
    heading = math.pi / 2.0 - theta
    forward_vec = np.asarray([math.cos(heading), -math.sin(heading)], dtype=np.float32)
    right_vec = np.asarray([math.sin(heading), math.cos(heading)], dtype=np.float32)
    return (np.asarray([x0, y0], dtype=np.float32)
            + forward * forward_vec + right * right_vec)


def _as_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class _TrackBank(object):
    def __init__(self, match_gate_m=4.0, max_misses=3,
                 velocity_momentum=0.65):
        self.match_gate_m = float(match_gate_m)
        self.max_misses = int(max_misses)
        self.velocity_momentum = float(velocity_momentum)
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, timestamp, horizon_steps, future_dt):
        timestamp = float(timestamp)
        unmatched = set(self.tracks)
        assignments = []
        order = sorted(range(len(detections)),
                       key=lambda idx: detections[idx]["score"], reverse=True)
        for det_index in order:
            detection = detections[det_index]
            if detection.get("world_xy") is None:
                continue
            candidates = []
            for track_id in unmatched:
                track = self.tracks[track_id]
                if track["label"] != detection["label"]:
                    continue
                dt = max(timestamp - track["last_time"], 0.0)
                expected = track["world_xy"] + track["world_velocity"] * dt
                distance = float(np.linalg.norm(
                    np.asarray(detection["world_xy"], dtype=np.float32) - expected))
                if distance <= self.match_gate_m:
                    candidates.append((distance, track_id))
            if candidates:
                _, track_id = min(candidates, key=lambda item: item[0])
                assignments.append((det_index, track_id))
                unmatched.remove(track_id)

        assigned = set()
        for det_index, track_id in assignments:
            assigned.add(det_index)
            detection = detections[det_index]
            track = self.tracks[track_id]
            world_xy = np.asarray(detection["world_xy"], dtype=np.float32)
            dt = max(timestamp - track["last_time"], 1e-3)
            measured_velocity = (world_xy - track["world_xy"]) / dt
            speed = float(np.linalg.norm(measured_velocity))
            if speed > 35.0:
                measured_velocity *= 35.0 / max(speed, 1e-6)
            track["world_velocity"] = (
                self.velocity_momentum * track["world_velocity"]
                + (1.0 - self.velocity_momentum) * measured_velocity)
            track["world_xy"] = world_xy
            track["score"] = float(detection["score"])
            track["last_time"] = timestamp
            track["hits"] += 1
            track["misses"] = 0

        for det_index, detection in enumerate(detections):
            if det_index in assigned or detection.get("world_xy") is None:
                continue
            track_id = self.next_id
            self.next_id += 1
            self.tracks[track_id] = {
                "track_id": track_id,
                "label": int(detection["label"]),
                "world_xy": np.asarray(detection["world_xy"], dtype=np.float32),
                "world_velocity": np.zeros(2, dtype=np.float32),
                "score": float(detection["score"]),
                "last_time": timestamp,
                "hits": 1,
                "misses": 0,
            }

        for track_id in list(unmatched):
            track = self.tracks[track_id]
            track["misses"] += 1
            if track["misses"] > self.max_misses:
                del self.tracks[track_id]

        output = []
        future_times = ((np.arange(int(horizon_steps), dtype=np.float32) + 1.0)
                        * float(future_dt))
        for track in self.tracks.values():
            age = max(timestamp - track["last_time"], 0.0)
            current = track["world_xy"] + track["world_velocity"] * age
            future = (current[None, :]
                      + future_times[:, None] * track["world_velocity"][None, :])
            output.append({
                "track_id": int(track["track_id"]),
                "label": int(track["label"]),
                "score": float(track["score"]),
                "hits": int(track["hits"]),
                "misses": int(track["misses"]),
                "age": float(age),
                "current_world_xy": current.tolist(),
                "world_velocity_xy": track["world_velocity"].tolist(),
                "predicted_world_xy": future.tolist(),
                "gt_actor_id": None,
                "gt_match_distance_m": None,
            })
        return output


class Month3PredictionProbe(object):
    """Sparse diagnostic inference; never modifies the driving output."""

    def __init__(self, path, every=20, offset=4, start_step=1804,
                 end_step=2484, fine_every=4, fine_start_step=2404,
                 fine_end_step=2484, horizon_steps=3, future_dt=1.0,
                 rsu_index=0, flush_every=1, case_id=None, method=None,
                 seed=None, condition=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")
        self.every = max(1, int(every))
        self.offset = int(offset)
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        self.fine_every = max(1, int(fine_every))
        self.fine_start_step = int(fine_start_step)
        self.fine_end_step = int(fine_end_step)
        self.horizon_steps = max(1, int(horizon_steps))
        self.future_dt = float(future_dt)
        self.rsu_index = max(0, int(rsu_index))
        self.flush_every = max(1, int(flush_every))
        self.case_id = case_id or "unspecified"
        self.method = method or "unspecified"
        self.seed = None if seed in (None, "") else int(seed)
        self.condition = condition or "unspecified"
        self.count = 0
        self.track_banks = {
            "vehicle": _TrackBank(),
            "rsu": _TrackBank(),
            "fusion": _TrackBank(),
        }

    @classmethod
    def from_env(cls):
        path = os.environ.get("MONTH3_PRED_PATH", "").strip()
        if not path:
            return None
        return cls(
            path=path,
            every=os.environ.get("MONTH3_PRED_EVERY", "20"),
            offset=os.environ.get("MONTH3_PRED_OFFSET", "4"),
            start_step=os.environ.get("MONTH3_PRED_START_STEP", "1804"),
            end_step=os.environ.get("MONTH3_PRED_END_STEP", "2484"),
            fine_every=os.environ.get("MONTH3_PRED_FINE_EVERY", "4"),
            fine_start_step=os.environ.get("MONTH3_PRED_FINE_START_STEP", "2404"),
            fine_end_step=os.environ.get("MONTH3_PRED_FINE_END_STEP", "2484"),
            horizon_steps=os.environ.get("MONTH3_PRED_HORIZON_STEPS", "3"),
            future_dt=os.environ.get("MONTH3_PRED_FUTURE_DT", "1.0"),
            rsu_index=os.environ.get("MONTH3_PRED_RSU_INDEX", "0"),
            flush_every=os.environ.get("MONTH3_PRED_FLUSH_EVERY", "1"),
            case_id=os.environ.get("HIGHRISK_CASE_ID", "unspecified"),
            method=os.environ.get("HIGHRISK_METHOD", "unspecified"),
            seed=os.environ.get("HIGHRISK_SEED", ""),
            condition=os.environ.get("HIGHRISK_PROFILE", "unspecified"),
        )

    def should_sample(self, step):
        step = int(step)
        coarse = (self.start_step <= step <= self.end_step
                  and (step - self.offset) % self.every == 0)
        fine = (self.fine_start_step <= step <= self.fine_end_step
                and (step - self.offset) % self.fine_every == 0)
        return coarse or fine

    @staticmethod
    def _first_available(values, preferred=0):
        values = list(values or [])
        if preferred < len(values) and values[preferred] is not None:
            return values[preferred]
        for value in values:
            if value is not None:
                return value
        return None

    @staticmethod
    def _single_source_inference(source_raw, perception_dataloader,
                                 perception_model, device):
        if source_raw is None:
            raise ValueError("source data unavailable")
        from opencood.tools import inference_utils, train_utils
        import torch

        extra_source = {"car_data": [source_raw], "rsu_data": []}
        data = perception_dataloader.__getitem__(
            idx=None, extra_source=extra_source)
        batch = perception_dataloader.collate_batch_test(
            [data], online_eval_only=True)
        batch = train_utils.to_device(batch, device)
        with torch.no_grad():
            return inference_utils.inference_single_from_intermediate_fusion_multiclass(
                batch, perception_model, perception_dataloader,
                online_eval_only=True)

    @staticmethod
    def _detections(result, source_raw):
        if not isinstance(result, dict):
            return []
        boxes_by_class = result.get("pred_box_tensor")
        scores_by_class = result.get("pred_score")
        if not isinstance(boxes_by_class, list):
            boxes_by_class = [boxes_by_class]
        if not isinstance(scores_by_class, list):
            scores_by_class = [scores_by_class]
        pose = _source_pose(_measurement(source_raw))
        detections = []
        for class_index, boxes_value in enumerate(boxes_by_class):
            boxes = _as_numpy(boxes_value)
            scores = (_as_numpy(scores_by_class[class_index])
                      if class_index < len(scores_by_class) else None)
            if boxes is None or boxes.size == 0:
                continue
            boxes = np.asarray(boxes)
            if boxes.ndim == 2:
                boxes = boxes[None, ...]
            scores = (np.ones(len(boxes), dtype=np.float32) if scores is None
                      else np.asarray(scores).reshape(-1))
            label = (CLASS_LABELS[class_index]
                     if class_index < len(CLASS_LABELS) else class_index)
            for index, box in enumerate(boxes):
                planar = np.asarray(box, dtype=np.float32)
                if planar.ndim != 2 or planar.shape[0] < 4 or planar.shape[1] < 2:
                    continue
                # Post-process output is [forward, right]; the driving path
                # swaps x/y before using it. Preserve raw corners and record
                # the explicit [right, forward] conversion here.
                center_forward_right = planar[:4, :2].mean(axis=0)
                center_right_forward = np.asarray(
                    [center_forward_right[1], center_forward_right[0]],
                    dtype=np.float32)
                world_xy = (_local_right_forward_to_world(
                    center_right_forward, pose) if pose is not None else None)
                detections.append({
                    "label": int(label),
                    "score": float(scores[index]) if index < len(scores) else 1.0,
                    "confidence": float(scores[index]) if index < len(scores) else 1.0,
                    "uncertainty_proxy": (
                        1.0 - float(scores[index]) if index < len(scores) else 0.0),
                    "box_local_forward_right": planar.tolist(),
                    "center_local_right_forward": center_right_forward.tolist(),
                    "world_xy": None if world_xy is None else world_xy.tolist(),
                })
        return detections

    @staticmethod
    def _associate_gt(tracks, actor_gt):
        candidates = []
        for actor_id, actor in (actor_gt or {}).items():
            if not isinstance(actor, dict):
                continue
            location = actor.get("loc")
            if not isinstance(location, (list, tuple)) or len(location) < 2:
                continue
            actor_type = actor.get("tpe")
            try:
                actor_type = int(actor_type)
            except Exception:
                actor_type = None
            candidates.append((
                str(actor_id), np.asarray(location[:2], dtype=np.float32), actor_type))
        unused = set(item[0] for item in candidates)
        for track in sorted(tracks, key=lambda item: item.get("score", 0.0),
                            reverse=True):
            current = np.asarray(track["current_world_xy"], dtype=np.float32)
            distances = []
            for actor_id, position, actor_type in candidates:
                if actor_id not in unused:
                    continue
                if actor_type is not None and actor_type != int(track["label"]):
                    continue
                distances.append((float(np.linalg.norm(current - position)), actor_id))
            if not distances:
                continue
            distance, actor_id = min(distances, key=lambda item: item[0])
            if distance <= 4.0:
                track["gt_actor_id"] = actor_id
                track["gt_match_distance_m"] = distance
                unused.remove(actor_id)

    def record_results(self, timestamp, step, vehicle_result, rsu_result,
                       fused_result, vehicle_raw, rsu_raw, actor_gt,
                       errors=None):
        timestamp = _timestamp_seconds(timestamp, step)
        source_inputs = {
            "vehicle": (vehicle_result, vehicle_raw),
            "rsu": (rsu_result, rsu_raw),
            "fusion": (fused_result, vehicle_raw),
        }
        sources = {}
        for source_name, pair in source_inputs.items():
            result, raw = pair
            detections = self._detections(result, raw)
            tracks = self.track_banks[source_name].update(
                detections, timestamp, self.horizon_steps, self.future_dt)
            self._associate_gt(tracks, actor_gt)
            sources[source_name] = {
                "available": result is not None,
                "source_pose": _json_value(_source_pose(_measurement(raw))),
                "detection_count": len(detections),
                "detections": detections,
                "tracks": tracks,
            }

        record = {
            "schema_version": "month3_prediction_probe_v2",
            "case_id": self.case_id,
            "method": self.method,
            "seed": self.seed,
            "condition": self.condition,
            "timestamp": timestamp,
            "step": int(step),
            "future_dt": self.future_dt,
            "horizon_steps": self.horizon_steps,
            "sources": sources,
            "actor_gt_world": _json_value(actor_gt or {}),
            "errors": dict(errors or {}),
            "evaluation_notice": (
                "actor_gt_world and gt_actor_id association are offline-only; "
                "probe results never enter planner/controller"),
            "coordinate_notice": (
                "detector [forward,right] is converted to [right,forward], then "
                "to CARLA world using lidar_pose and heading=pi/2-theta"),
        }
        self.handle.write(json.dumps(
            _json_value(record), ensure_ascii=False,
            separators=(",", ":")) + "\n")
        self.count += 1
        if self.count % self.flush_every == 0:
            self.handle.flush()

    def maybe_record(self, timestamp, step, car_data_raw, rsu_data_raw,
                     fused_result, perception_dataloader, perception_model,
                     device, collector):
        if not self.should_sample(step):
            return
        vehicle_raw = self._first_available(car_data_raw, 0)
        rsu_raw = self._first_available(rsu_data_raw, self.rsu_index)
        errors = {}
        vehicle_result = None
        rsu_result = None
        try:
            vehicle_result = self._single_source_inference(
                vehicle_raw, perception_dataloader, perception_model, device)
        except Exception as error:
            errors["vehicle"] = "{}: {}".format(type(error).__name__, error)
        try:
            rsu_result = self._single_source_inference(
                rsu_raw, perception_dataloader, perception_model, device)
        except Exception as error:
            errors["rsu"] = "{}: {}".format(type(error).__name__, error)
        try:
            actor_gt = collector.collect_actor_data()
        except Exception as error:
            actor_gt = {}
            errors["actor_gt"] = "{}: {}".format(type(error).__name__, error)
        self.record_results(
            timestamp=timestamp, step=step,
            vehicle_result=vehicle_result, rsu_result=rsu_result,
            fused_result=fused_result, vehicle_raw=vehicle_raw,
            rsu_raw=rsu_raw, actor_gt=actor_gt, errors=errors)

    def close(self):
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()
