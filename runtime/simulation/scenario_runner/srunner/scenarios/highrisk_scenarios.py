#!/usr/bin/env python
"""Deterministic high-risk scenarios for V2Xverse / CARLA 0.9.10.

The classes in this module are loaded by V2Xverse's ScenarioClassRegistry.
They intentionally avoid random actor selection and derive spawn geometry from
the route trigger waypoint so that a case can be reproduced with a fixed seed.
"""

from __future__ import print_function

import math

import carla
import py_trees

from agents.navigation.local_planner import RoadOption
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (
    ActorDestroy,
    ActorTransformSetter,
    HandBrakeVehicle,
    LaneChange,
    WaypointFollower,
)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (
    DriveDistance,
    InTriggerDistanceToLocation,
    InTriggerDistanceToVehicle,
)
from srunner.scenariomanager.timer import TimeOut
from srunner.scenarios.basic_scenario import BasicScenario
from . import ScenarioClassRegistry


def _forward_xy(waypoint):
    vector = waypoint.transform.get_forward_vector()
    length = math.sqrt(vector.x * vector.x + vector.y * vector.y)
    if length < 1e-6:
        raise RuntimeError("HighRisk: waypoint has an invalid forward vector")
    return vector.x / length, vector.y / length


def _dot_heading(first, second):
    ax, ay = _forward_xy(first)
    bx, by = _forward_xy(second)
    return ax * bx + ay * by


def _advance(waypoint, distance, step=2.0):
    current = waypoint
    remaining = max(float(distance), 0.0)
    while remaining > 1e-3:
        increment = min(step, remaining)
        candidates = current.next(increment)
        if not candidates:
            raise RuntimeError("HighRisk: route ends before requested advance")
        same_lane = [wp for wp in candidates
                     if wp.road_id == current.road_id and wp.lane_id == current.lane_id]
        current = same_lane[0] if same_lane else candidates[0]
        remaining -= increment
    return current


def _previous(waypoint, distance, step=2.0):
    current = waypoint
    remaining = max(float(distance), 0.0)
    while remaining > 1e-3:
        increment = min(step, remaining)
        candidates = current.previous(increment)
        if not candidates:
            raise RuntimeError("HighRisk: lane starts after requested spawn distance")
        same_lane = [wp for wp in candidates
                     if wp.road_id == current.road_id and wp.lane_id == current.lane_id]
        current = same_lane[0] if same_lane else candidates[0]
        remaining -= increment
    return current


def _find_next_junction(reference_waypoint, search_distance):
    current = reference_waypoint
    travelled = 0.0
    while travelled <= float(search_distance):
        if current.is_junction:
            junction = current.get_junction()
            if junction is not None:
                return junction, current
        candidates = current.next(2.0)
        if not candidates:
            break
        current = candidates[0]
        travelled += 2.0
    raise RuntimeError(
        "HighRisk: no junction found within {:.1f} m of trigger".format(search_distance))


def _junction_pair(reference_waypoint, mode, search_distance):
    junction, ego_junction_wp = _find_next_junction(reference_waypoint, search_distance)
    pairs = list(junction.get_waypoints(carla.LaneType.Driving))
    if not pairs:
        raise RuntimeError("HighRisk: junction has no driving-lane waypoint pairs")

    scored = []
    for entry_wp, exit_wp in pairs:
        if entry_wp.road_id == ego_junction_wp.road_id:
            continue
        dot = _dot_heading(reference_waypoint, entry_wp)
        if mode == "oncoming":
            score = dot                 # most negative heading is preferred
        elif mode == "crossing":
            score = abs(dot)            # closest to perpendicular is preferred
        else:
            raise ValueError("Unknown junction selection mode: {}".format(mode))
        scored.append((score, entry_wp, exit_wp))

    if not scored:
        raise RuntimeError("HighRisk: no non-ego junction approach found")
    scored.sort(key=lambda item: item[0])
    _, entry_wp, exit_wp = scored[0]
    return entry_wp, exit_wp, ego_junction_wp.transform.location


def _vehicle_transform(waypoint, z_offset=0.4):
    transform = waypoint.transform
    return carla.Transform(
        carla.Location(transform.location.x,
                       transform.location.y,
                       transform.location.z + z_offset),
        transform.rotation)


def _hidden_transform(transform):
    return carla.Transform(
        carla.Location(transform.location.x,
                       transform.location.y,
                       transform.location.z - 500.0),
        transform.rotation)


def _continue_plan(entry_wp, exit_wp, continuation_distance):
    plan = [(entry_wp, RoadOption.LANEFOLLOW),
            (exit_wp, RoadOption.LANEFOLLOW)]
    current = exit_wp
    travelled = 0.0
    while travelled < float(continuation_distance):
        candidates = current.next(3.0)
        if not candidates:
            break
        current = candidates[0]
        plan.append((current, RoadOption.LANEFOLLOW))
        travelled += 3.0
    return plan


class _HighRiskJunctionConflict(BasicScenario):
    """Shared deterministic implementation for junction vehicle conflicts."""

    scenario_name = "HighRiskJunctionConflict"
    selection_mode = "crossing"

    def __init__(self, world, ego_vehicles, config, randomize=False,
                 debug_mode=False, criteria_enable=True,
                 scenario_parameter=None, timeout=90):
        del randomize
        params = scenario_parameter or {}
        self.timeout = timeout
        self._map = CarlaDataProvider.get_map()
        self._reference_waypoint = self._map.get_waypoint(
            config.trigger_points[0].location)
        self._adversary_speed = float(params.get("adversary_speed_mps", 10.0))
        self._ego_trigger_distance = float(params.get("ego_trigger_distance_m", 20.0))
        self._spawn_distance = float(params.get("adversary_spawn_distance_m", 18.0))
        self._adversary_drive_distance = float(params.get("adversary_drive_distance_m", 35.0))
        self._ego_post_distance = float(params.get("ego_post_distance_m", 18.0))
        self._junction_search_distance = float(params.get("junction_search_distance_m", 55.0))
        self._actor_model = params.get("actor_model", "vehicle.audi.tt")
        self._visible_transform = None
        self._conflict_location = None
        self._plan = None
        super(_HighRiskJunctionConflict, self).__init__(
            self.scenario_name, ego_vehicles, config, world, debug_mode,
            criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        del config
        entry_wp, exit_wp, conflict_location = _junction_pair(
            self._reference_waypoint,
            self.selection_mode,
            self._junction_search_distance)
        spawn_wp = _previous(entry_wp, self._spawn_distance)
        self._visible_transform = _vehicle_transform(spawn_wp)
        self._conflict_location = conflict_location
        self._plan = [(spawn_wp, RoadOption.LANEFOLLOW)] + _continue_plan(
            entry_wp, exit_wp, self._adversary_drive_distance)

        actor = CarlaDataProvider.request_new_actor(
            self._actor_model, self._visible_transform)
        actor.set_simulate_physics(enabled=False)
        actor.set_transform(_hidden_transform(self._visible_transform))
        self.other_actors.append(actor)

    def _create_behavior(self):
        actor = self.other_actors[0]
        start = InTriggerDistanceToLocation(
            self.ego_vehicles[0], self._conflict_location,
            self._ego_trigger_distance,
            name="HighRiskEgoApproachesConflict")

        adversary_motion = py_trees.composites.Parallel(
            "HighRiskAdversaryMotion",
            policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        adversary_motion.add_child(WaypointFollower(
            actor, self._adversary_speed, plan=self._plan,
            avoid_collision=False,
            name="HighRiskAdversaryWaypointFollower"))
        adversary_motion.add_child(DriveDistance(
            actor, self._adversary_drive_distance,
            name="HighRiskAdversaryDriveDistance"))
        adversary_motion.add_child(TimeOut(15))

        sequence = py_trees.composites.Sequence(self.scenario_name + "Behavior")
        sequence.add_child(ActorTransformSetter(actor, self._visible_transform))
        sequence.add_child(HandBrakeVehicle(actor, True))
        sequence.add_child(start)
        sequence.add_child(HandBrakeVehicle(actor, False))
        sequence.add_child(adversary_motion)
        sequence.add_child(DriveDistance(
            self.ego_vehicles[0], self._ego_post_distance,
            name="HighRiskEgoPostConflictDistance"))
        sequence.add_child(ActorDestroy(actor))
        return sequence

    def _create_test_criteria(self):
        return [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()


@ScenarioClassRegistry.register
class HighRiskUnprotectedLeftTurn(_HighRiskJunctionConflict):
    """Oncoming vehicle conflict while the ego route performs a left turn."""

    scenario_name = "HighRiskUnprotectedLeftTurn"
    selection_mode = "oncoming"


@ScenarioClassRegistry.register
class HighRiskIllegalJunctionIntrusion(_HighRiskJunctionConflict):
    """A perpendicular vehicle ignores priority and enters the junction."""

    scenario_name = "HighRiskIllegalJunctionIntrusion"
    selection_mode = "crossing"


def _adjacent_driving_lane(reference_waypoint):
    candidates = [
        (reference_waypoint.get_right_lane(), "left"),
        (reference_waypoint.get_left_lane(), "right"),
    ]
    for waypoint, return_direction in candidates:
        if waypoint is None or waypoint.lane_type != carla.LaneType.Driving:
            continue
        if waypoint.lane_id * reference_waypoint.lane_id <= 0:
            continue
        return waypoint, return_direction
    raise RuntimeError("HighRiskCutIn: no same-direction adjacent driving lane")


@ScenarioClassRegistry.register
class HighRiskForcedCutIn(BasicScenario):
    """Deterministic short-distance forced merge into the ego lane."""

    def __init__(self, world, ego_vehicles, config, randomize=False,
                 debug_mode=False, criteria_enable=True,
                 scenario_parameter=None, timeout=75):
        del randomize
        params = scenario_parameter or {}
        self.timeout = timeout
        self._map = CarlaDataProvider.get_map()
        self._reference_waypoint = self._map.get_waypoint(
            config.trigger_points[0].location)
        self._actor_speed = float(params.get("actor_speed_mps", 8.0))
        self._spawn_ahead = float(params.get("spawn_ahead_distance_m", 14.0))
        self._trigger_distance = float(params.get("trigger_distance_m", 18.0))
        self._same_lane_distance = float(params.get("same_lane_distance_m", 1.0))
        self._lane_change_distance = float(params.get("lane_change_distance_m", 8.0))
        self._other_lane_distance = float(params.get("other_lane_distance_m", 15.0))
        self._ego_post_distance = float(params.get("ego_post_distance_m", 20.0))
        self._actor_model = params.get("actor_model", "vehicle.audi.a2")
        self._visible_transform = None
        self._lane_change_direction = None
        super(HighRiskForcedCutIn, self).__init__(
            "HighRiskForcedCutIn", ego_vehicles, config, world, debug_mode,
            criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        del config
        adjacent_wp, direction = _adjacent_driving_lane(self._reference_waypoint)
        spawn_wp = _advance(adjacent_wp, self._spawn_ahead)
        self._visible_transform = _vehicle_transform(spawn_wp)
        self._lane_change_direction = direction
        actor = CarlaDataProvider.request_new_actor(
            self._actor_model, self._visible_transform)
        actor.set_simulate_physics(enabled=False)
        actor.set_transform(_hidden_transform(self._visible_transform))
        self.other_actors.append(actor)

    def _create_behavior(self):
        actor = self.other_actors[0]
        sequence = py_trees.composites.Sequence("HighRiskForcedCutInBehavior")
        sequence.add_child(ActorTransformSetter(actor, self._visible_transform))
        sequence.add_child(HandBrakeVehicle(actor, True))
        sequence.add_child(InTriggerDistanceToVehicle(
            actor, self.ego_vehicles[0], self._trigger_distance,
            name="HighRiskCutInTrigger"))
        sequence.add_child(HandBrakeVehicle(actor, False))
        sequence.add_child(LaneChange(
            actor,
            speed=self._actor_speed,
            direction=self._lane_change_direction,
            distance_same_lane=self._same_lane_distance,
            distance_other_lane=self._other_lane_distance,
            distance_lane_change=self._lane_change_distance,
            name="HighRiskForcedMerge"))
        sequence.add_child(DriveDistance(
            self.ego_vehicles[0], self._ego_post_distance,
            name="HighRiskEgoAfterCutIn"))
        sequence.add_child(ActorDestroy(actor))
        return sequence

    def _create_test_criteria(self):
        return [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()
