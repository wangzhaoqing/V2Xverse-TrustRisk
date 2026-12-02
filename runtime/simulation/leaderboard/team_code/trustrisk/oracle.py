from __future__ import annotations

from typing import List

import numpy as np

from .geometry import world_to_local
from .types import TrajectoryPrediction


def _actor_label(type_id: str) -> int:
    if type_id.startswith("walker.pedestrian"):
        return 1
    if "bicycle" in type_id or "bike" in type_id or "motorcycle" in type_id:
        return 3
    return 0


def predict_carla_actors(
    ego_actor: object,
    horizon_steps: int = 10,
    future_dt: float = 0.2,
    max_distance: float = 60.0,
) -> List[TrajectoryPrediction]:
    """Simulation-only oracle used to validate the risk/decision logic first."""
    if ego_actor is None:
        return []
    world = ego_actor.get_world()
    ego_transform = ego_actor.get_transform()
    ego_location = ego_transform.location
    outputs: List[TrajectoryPrediction] = []
    future_times = (np.arange(horizon_steps, dtype=np.float32) + 1.0) * float(future_dt)

    actors = world.get_actors()
    candidates = list(actors.filter("vehicle.*")) + list(actors.filter("walker.pedestrian.*"))
    for actor in candidates:
        if int(actor.id) == int(ego_actor.id):
            continue
        loc = actor.get_location()
        distance = float(np.hypot(loc.x - ego_location.x, loc.y - ego_location.y))
        if distance > max_distance:
            continue
        vel = actor.get_velocity()
        world_positions = np.stack(
            [
                np.array([loc.x + vel.x * t, loc.y + vel.y * t], dtype=np.float32)
                for t in future_times
            ],
            axis=0,
        )
        local_positions = np.stack(
            [world_to_local(p, ego_transform) for p in world_positions], axis=0
        )
        extent = actor.bounding_box.extent
        radius = float(np.hypot(extent.x, extent.y))
        actor_transform = actor.get_transform()
        try:
            wheels = int(actor.attributes.get('number_of_wheels', 0))
        except (TypeError, ValueError):
            wheels = 0
        label = 3 if wheels == 2 else _actor_label(actor.type_id)
        yaw_local = float(np.deg2rad(actor_transform.rotation.yaw - ego_transform.rotation.yaw))
        box_offset = actor.bounding_box.location
        outputs.append(
            TrajectoryPrediction(
                track_id=int(actor.id),
                label=label,
                positions=local_positions,
                confidence=1.0,
                sigma=np.full(horizon_steps, 0.20, dtype=np.float32),
                source="carla_oracle",
                metadata={"radius": radius, "type_id": actor.type_id,
                          "number_of_wheels": wheels,
                          "half_length": float(extent.x) + abs(float(box_offset.x)),
                          "half_width": float(extent.y) + abs(float(box_offset.y)),
                          "yaw_local": yaw_local, "prediction_dt": float(future_dt)},
            )
        )
    return outputs
