from __future__ import division, print_function

"""Record CARLA snapshots and build non-causal ground-truth future tracks.

The builder is intentionally offline: frame ``i`` is paired with actor poses
that actually occurred after frame ``i``.  This is the Oracle needed to test
"correct future information -> risk -> decision" and must never be described
as an online predictor.
"""

import argparse
import bisect
import json
import math
from pathlib import Path

try:
    from .research_contracts import ActorPrediction, PredictionSet, SceneFrame
except (ImportError, ValueError):
    from research_contracts import ActorPrediction, PredictionSet, SceneFrame


def _actor_type(type_id):
    value = str(type_id or "").lower()
    if "walker" in value or "pedestrian" in value:
        return "pedestrian"
    if "bicycle" in value or "bike" in value:
        return "bicycle"
    if "vehicle" in value:
        return "vehicle"
    return "unknown"


class CarlaSnapshotWriter(object):
    """Minimal live recorder; CARLA is accessed only through passed objects."""

    def __init__(self, path, flush_every=1):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")
        self.flush_every = max(1, int(flush_every))
        self.count = 0

    def write(self, timestamp, ego_speed, raw_waypoints, ego_actor, actors,
              metadata=None):
        transform = ego_actor.get_transform()
        location = transform.location
        yaw = float(transform.rotation.yaw)
        actor_rows = []
        ego_id = getattr(ego_actor, "id", None)
        for actor in actors:
            if getattr(actor, "id", None) == ego_id:
                continue
            try:
                if not bool(actor.is_alive):
                    continue
            except Exception:
                pass
            try:
                point = actor.get_location()
            except Exception:
                continue
            type_id = str(getattr(actor, "type_id", ""))
            actor_rows.append({
                "actor_id": getattr(actor, "id", None),
                "actor_type": _actor_type(type_id),
                "type_id": type_id,
                "world_position": [float(point.x), float(point.y), float(point.z)],
            })
        record = {
            "timestamp": float(timestamp),
            "ego_speed": float(ego_speed),
            "raw_waypoints": raw_waypoints.tolist()
                if hasattr(raw_waypoints, "tolist") else raw_waypoints,
            "ego_world_pose": {
                "x": float(location.x), "y": float(location.y),
                "z": float(location.z), "yaw_deg": yaw,
            },
            "actors": actor_rows,
            "metadata": dict(metadata or {}),
        }
        self.handle.write(json.dumps(
            record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.count += 1
        if self.count % self.flush_every == 0:
            self.handle.flush()

    def close(self):
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _world_to_current_ego(world_position, ego_pose):
    dx = float(world_position[0]) - float(ego_pose["x"])
    dy = float(world_position[1]) - float(ego_pose["y"])
    yaw = math.radians(float(ego_pose["yaw_deg"]))
    forward = dx * math.cos(yaw) + dy * math.sin(yaw)
    right = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return [right, forward]


def _read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.lstrip().startswith("#"):
                rows.append(json.loads(line))
    rows.sort(key=lambda row: float(row["timestamp"]))
    return rows


def build_oracle_frames(input_path, output_path, prediction_dt=0.5,
                        horizon_seconds=7.0, min_points=2):
    rows = _read_jsonl(input_path)
    times = [float(row["timestamp"]) for row in rows]
    output_count = 0
    with Path(output_path).open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            current_time = float(row["timestamp"])
            current_actors = {
                actor.get("actor_id"): actor for actor in row.get("actors", [])
            }
            predictions = []
            sample_count = int(math.floor(
                float(horizon_seconds) / float(prediction_dt))) + 1
            for actor_id, current in current_actors.items():
                points = []
                for sample_index in range(sample_count):
                    target_time = current_time + sample_index * float(prediction_dt)
                    found_index = bisect.bisect_left(times, target_time, lo=index)
                    candidates = [candidate for candidate in
                                  (found_index - 1, found_index)
                                  if index <= candidate < len(rows)]
                    if not candidates:
                        break
                    nearest = min(candidates,
                                  key=lambda candidate: abs(times[candidate] - target_time))
                    if abs(times[nearest] - target_time) > float(prediction_dt) * 0.55:
                        break
                    future_actor = None
                    for candidate in rows[nearest].get("actors", []):
                        if candidate.get("actor_id") == actor_id:
                            future_actor = candidate
                            break
                    if future_actor is None:
                        break
                    points.append(_world_to_current_ego(
                        future_actor["world_position"], row["ego_world_pose"]))
                if len(points) < int(min_points):
                    continue
                predictions.append(ActorPrediction(
                    actor_id=actor_id,
                    actor_type=current.get("actor_type", "unknown"),
                    positions=points,
                    current_position=points[0],
                    confidence=1.0,
                    uncertainty=0.0,
                    source="oracle_ground_truth",
                    metadata={"non_causal_offline_truth": True},
                ))
            frame = SceneFrame(
                timestamp=current_time,
                ego_speed=row.get("ego_speed", 0.0),
                raw_waypoints=row.get("raw_waypoints", []),
                prediction_sets={
                    "oracle_ground_truth": PredictionSet(
                        "oracle_ground_truth", predictions,
                        timestamp=current_time,
                        metadata={"non_causal_offline_truth": True}),
                },
                metadata=row.get("metadata", {}),
            )
            handle.write(json.dumps(
                frame.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
            output_count += 1
    return output_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="raw CARLA snapshot JSONL")
    parser.add_argument("output", help="SceneFrame Oracle JSONL")
    parser.add_argument("--prediction-dt", type=float, default=0.5)
    parser.add_argument("--horizon", type=float, default=7.0)
    parser.add_argument("--min-points", type=int, default=2)
    args = parser.parse_args()
    count = build_oracle_frames(
        args.input, args.output,
        prediction_dt=args.prediction_dt,
        horizon_seconds=args.horizon,
        min_points=args.min_points,
    )
    print("GROUND-TRUTH ORACLE FRAMES:", count)


if __name__ == "__main__":
    main()

