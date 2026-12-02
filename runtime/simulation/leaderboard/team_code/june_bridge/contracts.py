from __future__ import division, print_function

"""Stable JSON contract shared by CV, HiVT, fusion and Conformal stages."""

import math

import numpy as np


SCHEMA_VERSION = "june_prediction_bridge_v1"
LABEL_TO_TYPE = {
    0: "vehicle",
    1: "pedestrian",
    2: "cyclist",
    3: "cyclist",
}


def _value(item, names, default=None):
    for name in names:
        if isinstance(item, dict) and name in item:
            return item[name]
        if hasattr(item, name):
            return getattr(item, name)
    return default


def _finite(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _agent_type(item):
    explicit = _value(item, ("agent_type", "actor_type", "target_class"), None)
    if explicit is not None and not isinstance(explicit, (int, np.integer)):
        text = str(explicit).lower()
        if "walk" in text or "ped" in text:
            return "pedestrian"
        if "cycl" in text or "bike" in text or "bicycle" in text:
            return "cyclist"
        if "veh" in text or "car" in text:
            return "vehicle"
    label = _value(item, ("label", "tpe", "class_id"), -1)
    try:
        return LABEL_TO_TYPE.get(int(label), "unknown")
    except (TypeError, ValueError):
        return "unknown"


def _trajectory_array(item):
    value = _value(item, ("trajectories", "positions", "trajectory"), [])
    array = np.asarray(value, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0, 0, 2), dtype=np.float32)
    if array.ndim == 2 and array.shape[-1] >= 2:
        array = array[None, :, :2]
    elif array.ndim == 3 and array.shape[-1] >= 2:
        array = array[:, :, :2]
    else:
        return np.zeros((0, 0, 2), dtype=np.float32)
    return array


def _probabilities(item, mode_count):
    raw = _value(item, ("probabilities", "mode_probabilities", "scores"), None)
    if raw is None:
        confidence = _finite(_value(item, ("confidence", "score"), 1.0), 1.0)
        if mode_count == 1:
            return [confidence]
        return [1.0 / float(mode_count)] * mode_count
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    if values.size != mode_count:
        return [1.0 / float(mode_count)] * mode_count
    values = np.maximum(values, 0.0)
    total = float(np.sum(values))
    if total <= 1e-12:
        return [1.0 / float(mode_count)] * mode_count
    return (values / total).tolist()


def _uncertainty(item, mode_count, horizon):
    raw = _value(
        item,
        ("uncertainty_radius", "conformal_radius", "sigma", "uncertainty"),
        0.0,
    )
    values = np.asarray(raw, dtype=np.float32)
    if values.ndim == 0:
        values = np.full((mode_count, horizon), float(values), dtype=np.float32)
    elif values.ndim == 1:
        if values.size == horizon:
            values = np.tile(values[None, :], (mode_count, 1))
        elif values.size == mode_count:
            values = np.tile(values[:, None], (1, horizon))
        else:
            values = np.zeros((mode_count, horizon), dtype=np.float32)
    elif values.ndim >= 2:
        values = values.reshape(values.shape[0], values.shape[1])
        if values.shape != (mode_count, horizon):
            values = np.zeros((mode_count, horizon), dtype=np.float32)
    values = np.maximum(values, 0.0)
    return values.tolist()


def normalize_prediction(source, item, source_timestamp, delivery_timestamp,
                         latency_steps=0):
    trajectories = _trajectory_array(item)
    if trajectories.shape[0] == 0:
        return None
    modes, horizon = int(trajectories.shape[0]), int(trajectories.shape[1])
    track_id = _value(item, ("track_id", "actor_id", "target_actor_id", "id"), None)
    metadata = _value(item, ("metadata",), {})
    if not isinstance(metadata, dict):
        metadata = {}
    return {
        "schema_version": SCHEMA_VERSION,
        "source": str(source),
        "track_id": None if track_id is None else str(track_id),
        "agent_type": _agent_type(item),
        "coordinate_frame": str(_value(
            item, ("coordinate_frame",), metadata.get("coordinate_frame", "ego_local"))),
        "source_timestamp": _finite(source_timestamp),
        "delivery_timestamp": _finite(delivery_timestamp),
        "latency_s": max(0.0, _finite(delivery_timestamp) - _finite(source_timestamp)),
        "latency_steps": int(latency_steps or 0),
        "trajectories": trajectories.tolist(),
        "probabilities": _probabilities(item, modes),
        "uncertainty_radius": _uncertainty(item, modes, horizon),
        "detection_confidence": _finite(
            _value(item, ("confidence", "detection_confidence", "score"), 1.0), 1.0),
        "vehicle_reliability": _value(item, ("vehicle_reliability",), None),
        "rsu_reliability": _value(item, ("rsu_reliability",), None),
        "conflict_score": _value(item, ("conflict_score",), None),
        "risk_mode_index": _value(item, ("risk_mode_index",), None),
        "future_valid_mask": _value(item, ("future_valid_mask",), None),
        "metadata": metadata,
    }


def normalize_source(source, predictions, source_timestamp, delivery_timestamp,
                     latency_steps=0):
    records = []
    for item in predictions or []:
        record = normalize_prediction(
            source, item, source_timestamp, delivery_timestamp, latency_steps)
        if record is not None:
            records.append(record)
    return records

