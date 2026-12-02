"""TrustRisk v7 freeze candidate: one decision class, Python 3.7.

L0/L1 retain navigation steering; L2 owns checked alternatives; L3 brakes.
"""
from __future__ import division, print_function

import json
import math
import os
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

try:
    from .route_resync import planner_target_is_forward
except (ImportError, ValueError):
    # Standalone regression tests load this file without package context.
    from route_resync import planner_target_is_forward

try:
    import carla
except Exception:
    carla = None

STATE_NORMAL = "NORMAL"
STATE_WARNING = "WARNING"
STATE_REPLAN = "REPLAN"
STATE_TAKEOVER = "TAKEOVER"
# Legacy compatibility symbol.  New results never emit HOLD as an independent
# state; a blocker wait is L2/REPLAN and an emergency stop is L3/TAKEOVER.
STATE_HOLD = "HOLD"

LEVEL_NORMAL = 0
LEVEL_WARNING = 1
LEVEL_REPLAN = 2
LEVEL_TAKEOVER = 3




class ActorRisk(object):
    def __init__(self, actor_id=None, actor_type="unknown", region="none",
                 current_right=float("inf"), current_forward=float("inf"),
                 current_clearance=float("inf"), min_clearance=float("inf"),
                 min_ttc=float("inf"), max_risk=0.0, closing=False,
                 path_relevant=False, hard_relevant=False,
                 hard_violation=False, rear_soft_risk=0.0, reason="none",
                 current_source="prediction", carla_type_id="",
                 current_world_xyz=None, prediction_first_xy=None,
                 alignment_error=float("inf"), actor_radius=float("nan"),
                 combined_radius=float("nan"), warning_ttc=float("inf"),
                 admissible_ttc=float("inf"), collision_ttc=float("inf"),
                 lateral_velocity=0.0, forward_velocity=0.0,
                 time_to_enter=float("inf"), moving_toward_corridor=False,
                 predicted_enters_swept=False, side_vru_watch=False,
                 swept_lateral_distance=float("inf"), actor_speed=float("nan"),
                 current_path_relevant=False, time_to_clear=float("inf"),
                 blocker_occupancy_radius=float("nan"),
                 blocker_occupancy_reason="unknown",
                 path_relevance_radius=float("nan"),
                 path_relevance_reason="legacy_combined_radius",
                 native_keep_path_relevant=False,
                 route_reference_path_relevant=False,
                 blocker_candidate=False, blocker_confirmed=False,
                 blocker_kind="none", blocker_duration=0.0):
        self.actor_id = actor_id
        self.actor_type = str(actor_type)
        self.region = str(region)
        self.current_right = float(current_right)
        self.current_forward = float(current_forward)
        self.current_clearance = float(current_clearance)
        self.min_clearance = float(min_clearance)
        # Compatibility: min_ttc now means the admissible-boundary TTC.
        self.min_ttc = float(min_ttc)
        self.warning_ttc = float(warning_ttc)
        self.admissible_ttc = float(admissible_ttc)
        self.collision_ttc = float(collision_ttc)
        self.max_risk = float(max_risk)
        self.closing = bool(closing)
        self.path_relevant = bool(path_relevant)
        self.hard_relevant = bool(hard_relevant)
        self.hard_violation = bool(hard_violation)
        self.rear_soft_risk = float(rear_soft_risk)
        self.reason = str(reason)
        self.current_source = str(current_source)
        self.carla_type_id = str(carla_type_id or "")
        xyz = current_world_xyz if current_world_xyz is not None else (float("nan"),) * 3
        self.current_world_xyz = tuple(float(v) for v in xyz[:3])
        first = prediction_first_xy if prediction_first_xy is not None else (float("inf"), float("inf"))
        self.prediction_first_right = float(first[0])
        self.prediction_first_forward = float(first[1])
        self.alignment_error = float(alignment_error)
        self.actor_radius = float(actor_radius)
        self.combined_radius = float(combined_radius)
        self.lateral_velocity = float(lateral_velocity)
        self.forward_velocity = float(forward_velocity)
        self.time_to_enter = float(time_to_enter)
        self.moving_toward_corridor = bool(moving_toward_corridor)
        self.predicted_enters_swept = bool(predicted_enters_swept)
        self.side_vru_watch = bool(side_vru_watch)
        self.swept_lateral_distance = float(swept_lateral_distance)
        self.actor_speed = float(actor_speed)
        self.current_path_relevant = bool(current_path_relevant)
        self.time_to_clear = float(time_to_clear)
        self.blocker_occupancy_radius = float(blocker_occupancy_radius)
        self.blocker_occupancy_reason = str(blocker_occupancy_reason)
        self.path_relevance_radius = float(path_relevance_radius)
        self.path_relevance_reason = str(path_relevance_reason)
        self.native_keep_path_relevant = bool(native_keep_path_relevant)
        self.route_reference_path_relevant = bool(
            route_reference_path_relevant)
        self.blocker_candidate = bool(blocker_candidate)
        self.blocker_confirmed = bool(blocker_confirmed)
        self.blocker_kind = str(blocker_kind)
        self.blocker_duration = float(blocker_duration)

    @staticmethod
    def _finite_or_none(value):
        return float(value) if np.isfinite(value) else None

    def to_dict(self):
        actor_id = self.actor_id.item() if isinstance(self.actor_id, np.generic) else self.actor_id
        return {
            "actor_id": actor_id,
            "actor_type": self.actor_type,
            "region": self.region,
            "current_right": self._finite_or_none(self.current_right),
            "current_forward": self._finite_or_none(self.current_forward),
            "current_clearance": self._finite_or_none(self.current_clearance),
            "min_clearance": self._finite_or_none(self.min_clearance),
            "min_ttc": self._finite_or_none(self.min_ttc),
            "warning_ttc": self._finite_or_none(self.warning_ttc),
            "admissible_ttc": self._finite_or_none(self.admissible_ttc),
            "collision_ttc": self._finite_or_none(self.collision_ttc),
            "max_risk": self.max_risk,
            "closing": self.closing,
            "path_relevant": self.path_relevant,
            "hard_relevant": self.hard_relevant,
            "hard_violation": self.hard_violation,
            "rear_soft_risk": self.rear_soft_risk,
            "reason": self.reason,
            "current_source": self.current_source,
            "carla_type_id": self.carla_type_id,
            "current_world_xyz": [self._finite_or_none(v) for v in self.current_world_xyz],
            "prediction_first_xy": [
                self._finite_or_none(self.prediction_first_right),
                self._finite_or_none(self.prediction_first_forward),
            ],
            "alignment_error": self._finite_or_none(self.alignment_error),
            "actor_radius": self._finite_or_none(self.actor_radius),
            "combined_radius": self._finite_or_none(self.combined_radius),
            "lateral_velocity": self.lateral_velocity,
            "forward_velocity": self.forward_velocity,
            "time_to_enter": self._finite_or_none(self.time_to_enter),
            "moving_toward_corridor": self.moving_toward_corridor,
            "predicted_enters_swept": self.predicted_enters_swept,
            "side_vru_watch": self.side_vru_watch,
            "swept_lateral_distance": self._finite_or_none(self.swept_lateral_distance),
            "actor_speed": self._finite_or_none(self.actor_speed),
            "current_path_relevant": self.current_path_relevant,
            "time_to_clear": self._finite_or_none(self.time_to_clear),
            "blocker_occupancy_radius": self._finite_or_none(
                self.blocker_occupancy_radius),
            "blocker_occupancy_reason": self.blocker_occupancy_reason,
            "path_relevance_radius": self._finite_or_none(
                self.path_relevance_radius),
            "path_relevance_reason": self.path_relevance_reason,
            "native_keep_path_relevant": self.native_keep_path_relevant,
            "route_reference_path_relevant": (
                self.route_reference_path_relevant),
            "blocker_candidate": self.blocker_candidate,
            "blocker_confirmed": self.blocker_confirmed,
            "blocker_kind": self.blocker_kind,
            "blocker_duration": self.blocker_duration,
        }

class TrajectoryMetrics(object):
    """Three-tier safety plus separated warning/admissible/collision TTC."""
    def __init__(self, collision_free=True, admissible_safe=None,
                 preferred_safe=True, min_clearance=float("inf"),
                 min_ttc=float("inf"), max_risk=0.0, rear_soft_risk=0.0,
                 hard_violation_count=0, relevant_actor_count=0,
                 critical_actor=None, global_min_clearance=None,
                 global_min_ttc=None, global_max_risk=None,
                 global_critical_actor=None, closest_front_actor=None,
                 actor_risks=None, hard_warning_ttc=float("inf"),
                 hard_admissible_ttc=None, hard_collision_ttc=float("inf")):
        self.collision_free = bool(collision_free)
        self.admissible_safe = bool(
            self.collision_free and hard_violation_count == 0
            if admissible_safe is None else admissible_safe)
        self.preferred_safe = bool(preferred_safe)
        self.min_clearance = float(min_clearance)
        self.min_ttc = float(min_ttc)
        self.max_risk = float(max_risk)
        self.hard_min_clearance = self.min_clearance
        self.hard_min_ttc = self.min_ttc
        self.hard_warning_ttc = float(hard_warning_ttc)
        self.hard_admissible_ttc = float(
            self.min_ttc if hard_admissible_ttc is None else hard_admissible_ttc)
        self.hard_collision_ttc = float(hard_collision_ttc)
        self.hard_max_risk = self.max_risk
        self.global_min_clearance = float(
            self.min_clearance if global_min_clearance is None else global_min_clearance)
        self.global_min_ttc = float(
            self.min_ttc if global_min_ttc is None else global_min_ttc)
        self.global_max_risk = float(
            self.max_risk if global_max_risk is None else global_max_risk)
        self.rear_soft_risk = float(rear_soft_risk)
        self.hard_violation_count = int(hard_violation_count)
        self.relevant_actor_count = int(relevant_actor_count)
        self.critical_actor = critical_actor if critical_actor is not None else ActorRisk()
        self.global_critical_actor = (
            global_critical_actor if global_critical_actor is not None else self.critical_actor)
        self.closest_front_actor = (
            closest_front_actor if closest_front_actor is not None else ActorRisk())
        self.actor_risks = list(actor_risks or [])

    @property
    def hard_safe(self):
        return self.admissible_safe

    @property
    def safety_tier(self):
        if self.preferred_safe:
            return "preferred"
        if self.admissible_safe:
            return "admissible"
        if self.collision_free:
            return "collision_free_only"
        return "unsafe"

    @property
    def active_conflict(self):
        return bool((not self.preferred_safe) or self.hard_max_risk > 0.55 or
                    self.hard_min_clearance < 1.5 or self.hard_warning_ttc < 2.0)

    @staticmethod
    def _finite_or_none(value):
        return float(value) if np.isfinite(value) else None

    def to_dict(self):
        return {
            "collision_free": self.collision_free,
            "admissible_safe": self.admissible_safe,
            "hard_safe": self.hard_safe,
            "preferred_safe": self.preferred_safe,
            "safety_tier": self.safety_tier,
            "min_clearance": self._finite_or_none(self.min_clearance),
            "min_ttc": self._finite_or_none(self.min_ttc),
            "max_risk": self.max_risk,
            "hard_min_clearance": self._finite_or_none(self.hard_min_clearance),
            "hard_min_ttc": self._finite_or_none(self.hard_min_ttc),
            "hard_warning_ttc": self._finite_or_none(self.hard_warning_ttc),
            "hard_admissible_ttc": self._finite_or_none(self.hard_admissible_ttc),
            "hard_collision_ttc": self._finite_or_none(self.hard_collision_ttc),
            "hard_max_risk": self.hard_max_risk,
            "global_min_clearance": self._finite_or_none(self.global_min_clearance),
            "global_min_ttc": self._finite_or_none(self.global_min_ttc),
            "global_max_risk": self.global_max_risk,
            "rear_soft_risk": self.rear_soft_risk,
            "hard_violation_count": self.hard_violation_count,
            "relevant_actor_count": self.relevant_actor_count,
            "critical_actor": self.critical_actor.to_dict(),
            "global_critical_actor": self.global_critical_actor.to_dict(),
            "closest_front_actor": self.closest_front_actor.to_dict(),
            "actor_risks": [item.to_dict() for item in self.actor_risks],
        }

class PathCandidate(object):
    def __init__(self, name, points, side="keep", legal=True,
                 lane_change=False, target_lane_id=None,
                 target_lane_key=None, route_cost=0.0, reason=""):
        self.name = str(name)
        self.points = np.asarray(points, dtype=np.float32)
        self.side = str(side)
        self.legal = bool(legal)
        self.lane_change = bool(lane_change)
        self.target_lane_id = target_lane_id
        self.target_lane_key = target_lane_key
        self.route_cost = float(route_cost)
        self.reason = str(reason)
        self.generation_source = "unknown"
        self.boundary_diag = {}

    def to_dict(self):
        return {
            "name": self.name,
            "side": self.side,
            "legal": self.legal,
            "lane_change": self.lane_change,
            "target_lane_id": self.target_lane_id,
            "target_lane_key": self.target_lane_key,
            "route_cost": self.route_cost,
            "reason": self.reason,
            "generation_source": self.generation_source,
            "boundary_diag": dict(self.boundary_diag),
        }


class MotionProfile(object):
    def __init__(self, name, kind, end_progress, wait_seconds=0.0,
                 stop_seconds=0.0, comfort_cost=0.0):
        self.name = str(name)
        self.kind = str(kind)
        self.end_progress = float(end_progress)
        self.wait_seconds = float(wait_seconds)
        self.stop_seconds = float(stop_seconds)
        self.comfort_cost = float(comfort_cost)

    def to_dict(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "end_progress": self.end_progress,
            "wait_seconds": self.wait_seconds,
            "stop_seconds": self.stop_seconds,
            "comfort_cost": self.comfort_cost,
        }


class TrajectoryCandidate(object):
    def __init__(self, path, profile, waypoints, progress_ratio):
        self.path = path
        self.profile = profile
        self.waypoints = np.asarray(waypoints, dtype=np.float32)
        self.progress_ratio = float(progress_ratio)
        self.metrics = None
        self.cost = float("inf")
        self.cost_terms = {}
        self.efficiency_gain = 0.0
        self.l2_executable = False
        self.emergency_reserve_m = float("-inf")
        self.required_deceleration = float("inf")
        self.vru_hazard_actor_id = None
        self.blockage_adjusted_cost = float("inf")
        self.blockage_delay_cost = 0.0
        self.blocker_actor_id = None
        self.lane_reject_reason = "none"

    @property
    def name(self):
        return "{}+{}".format(self.path.name, self.profile.name)

    @property
    def moving(self):
        return bool(self.profile.kind != "stop" and self.progress_ratio > 0.03 and
                    self.waypoints.shape[0] > 0 and
                    float(np.max(np.linalg.norm(self.waypoints, axis=1))) > 0.10)

    @property
    def lane_change(self):
        return self.path.lane_change

    def to_dict(self):
        return {
            "name": self.name,
            "path": self.path.to_dict(),
            "profile": self.profile.to_dict(),
            "progress_ratio": self.progress_ratio,
            "moving": self.moving,
            "metrics": None if self.metrics is None else self.metrics.to_dict(),
            "cost": self.cost,
            "cost_terms": dict(self.cost_terms),
            "efficiency_gain": self.efficiency_gain,
            "l2_executable": self.l2_executable,
            "emergency_reserve_m": (
                self.emergency_reserve_m if np.isfinite(self.emergency_reserve_m) else None),
            "required_deceleration": (
                self.required_deceleration if np.isfinite(self.required_deceleration) else None),
            "vru_hazard_actor_id": self.vru_hazard_actor_id,
            "blockage_adjusted_cost": (
                self.blockage_adjusted_cost if np.isfinite(self.blockage_adjusted_cost) else None),
            "blockage_delay_cost": self.blockage_delay_cost,
            "blocker_actor_id": self.blocker_actor_id,
            "lane_reject_reason": self.lane_reject_reason,
        }

class DecisionResult(object):
    def __init__(self, level, state, execution_mode, reason, selected,
                 baseline, candidates, safe_candidates, shadow_best,
                 release_frames, release_required, cumulative_metrics):
        self.level = int(level)
        self.state = str(state)
        self.execution_mode = str(execution_mode)
        self.control_mode = str(execution_mode)
        self.reason = str(reason)
        self.selected = selected
        self.waypoints = np.asarray(selected.waypoints, dtype=np.float32)
        self.selected_candidate = selected.name
        self.baseline_metrics = baseline.metrics
        self.selected_metrics = selected.metrics
        self.shadow_best = shadow_best
        self.candidates = list(candidates)
        self.candidate_count = len(candidates)
        self.safe_candidate_count = len(safe_candidates)
        self.safe_moving_count = sum(1 for item in safe_candidates if item.moving)
        self.release_safe_frames = int(release_frames)
        self.release_required_frames = int(release_required)
        self.cumulative_metrics = dict(cumulative_metrics)

    @property
    def max_risk(self):
        return self.selected_metrics.hard_max_risk

    @property
    def min_clearance(self):
        return self.selected_metrics.hard_min_clearance

    @property
    def min_ttc(self):
        return self.selected_metrics.hard_min_ttc

    def overlay_text(self):
        ttc = ("inf" if not np.isfinite(self.min_ttc)
               else "{:.1f}".format(self.min_ttc))
        clearance = ("inf" if not np.isfinite(self.min_clearance)
                     else "{:.2f}".format(self.min_clearance))
        base = "L{} {} {} tier:{} hC:{} TTC:{}".format(
            self.level, self.state, self.selected.name,
            self.selected_metrics.safety_tier, clearance, ttc)
        if self.level == LEVEL_TAKEOVER or self.release_safe_frames > 0:
            base += " rel:{}/{}".format(
                self.release_safe_frames, self.release_required_frames)
        return base

    @staticmethod
    def _bucket(value, resolution=0.5):
        if not np.isfinite(value):
            return None
        return round(float(value) / resolution) * resolution

    def log_signature(self):
        critical = self.selected_metrics.critical_actor
        near = self.selected_metrics.closest_front_actor
        shadow_name = "none" if self.shadow_best is None else self.shadow_best.name
        return (
            self.level, self.state, self.execution_mode, self.selected.name,
            shadow_name, self.safe_moving_count, self.release_safe_frames,
            critical.actor_id, critical.reason,
            self._bucket(critical.current_right),
            self._bucket(critical.current_forward),
            self._bucket(self.selected_metrics.hard_min_clearance),
            near.actor_id, near.region,
            self._bucket(near.current_right),
            self._bucket(near.current_forward),
            getattr(self, "hold_actor_id", None),
            getattr(self, "hold_clear_frames", 0),
            getattr(self, "hold_status", "none"),
            self.reason,
        )

    def log_text(self):
        """Compact one-line operational log.

        Keep the console focused on the actual driving decision. Full risk
        telemetry is still preserved in ``to_dict()`` and the debug buffer,
        so removing console noise does not remove diagnostic information.
        """
        # Prefer the actor that actually explains the decision. A currently
        # confirmed blocker is more informative than the selected trajectory's
        # critical actor (which can be an unrelated rear actor after stopping).
        cause = None
        for actor in getattr(self.baseline_metrics, "actor_risks", []) or []:
            if bool(getattr(actor, "blocker_confirmed", False)):
                cause = actor
                break
        if cause is None:
            for actor in getattr(self.baseline_metrics, "actor_risks", []) or []:
                if (bool(getattr(actor, "hard_relevant", False)) or
                        bool(getattr(actor, "side_vru_watch", False))):
                    cause = actor
                    break

        parts = [
            "L{}".format(self.level),
            "state={}".format(self.state),
            "mode={}".format(self.execution_mode),
            "action={}".format(self.selected.name),
        ]

        hold_id = getattr(self, "hold_actor_id", None)
        if hold_id is not None:
            parts.append("hold={}".format(hold_id))
            parts.append("hold_pos={:.2f}m".format(
                float(getattr(self, "hold_actor_forward", 0.0))))
        elif cause is not None and getattr(cause, "actor_id", None) is not None:
            parts.append("actor={}/{}".format(
                cause.actor_id, cause.actor_type))
            parts.append("pos=({:.2f},{:.2f})".format(
                float(cause.current_right), float(cause.current_forward)))
            if bool(getattr(cause, "blocker_confirmed", False)):
                parts.append("blocker=confirmed")
            tte = getattr(cause, "time_to_enter", float("inf"))
            if np.isfinite(tte):
                parts.append("TTE={:.2f}".format(float(tte)))

        # Main console only needs the high-level reason key. Detailed lane
        # rejection diagnostics remain available through debug/to_dict data.
        reason_key = str(self.reason).split(":", 1)[0]
        parts.append("reason={}".format(reason_key))
        return " ".join(parts)

    def to_dict(self):
        selected = self.selected.to_dict()
        baseline = self.baseline_metrics.to_dict()
        shadow = None if self.shadow_best is None else self.shadow_best.to_dict()
        return {
            "level": self.level,
            "state": self.state,
            "execution_mode": self.execution_mode,
            "control_mode": self.control_mode,
            "reason": self.reason,
            "internal_waypoint_frame": getattr(
                self, "internal_waypoint_frame", "right_forward"),
            "output_waypoint_frame": getattr(
                self, "output_waypoint_frame", "unknown"),
            "output_waypoints": np.asarray(
                self.waypoints, dtype=np.float32).tolist(),
            "selected_candidate": self.selected.name,
            "selected_path": self.selected.path.name,
            "selected_profile": self.selected.profile.name,
            "candidate_count": self.candidate_count,
            "safe_candidate_count": self.safe_candidate_count,
            "safe_moving_count": self.safe_moving_count,
            "release_safe_frames": self.release_safe_frames,
            "release_required_frames": self.release_required_frames,
            "hold_actor_id": getattr(self, "hold_actor_id", None),
            "hold_clear_frames": getattr(self, "hold_clear_frames", 0),
            "hold_clear_required": getattr(self, "hold_clear_required", 0),
            "hold_status": getattr(self, "hold_status", "none"),
            "hold_actor_region": getattr(
                self, "hold_actor_region", "unknown"),
            "hold_actor_forward": getattr(
                self, "hold_actor_forward", 0.0),
            "hold_actor_path_relevant": getattr(
                self, "hold_actor_path_relevant", False),
            "baseline": baseline,
            "baseline_metrics": baseline,
            "selected": selected,
            "selected_metrics": selected["metrics"],
            "shadow_best": shadow,
            "candidates": [item.to_dict() for item in self.candidates],
            "cumulative_metrics": dict(self.cumulative_metrics),
        }


class ConflictEventCounter(object):
    def __init__(self, release_frames=3):
        self.release_frames = max(1, int(release_frames))
        self.active = False
        self.clear_frames = 0
        self.events = 0

    def update(self, active):
        active = bool(active)
        if active:
            if not self.active:
                self.events += 1
                self.active = True
            self.clear_frames = 0
        elif self.active:
            self.clear_frames += 1
            if self.clear_frames >= self.release_frames:
                self.active = False
                self.clear_frames = 0


class MetricTracker(object):
    def __init__(self, dt):
        self.dt = float(dt)
        self.baseline_conflicts = ConflictEventCounter(3)
        self.selected_conflicts = ConflictEventCounter(3)
        self.state_counts = Counter()
        self.path_counts = Counter()
        self.profile_counts = Counter()
        self.level_counts = Counter()
        self.total_stop_duration = 0.0
        self.unnecessary_stop_duration = 0.0
        self.unnecessary_stop_events = 0
        self._unnecessary_active = False
        self.lane_change_count = 0
        self._last_path = "keep"

    def update(self, ego_speed, level, state, selected, baseline):
        self.baseline_conflicts.update(baseline.metrics.active_conflict)
        self.selected_conflicts.update(selected.metrics.active_conflict)
        self.level_counts[int(level)] += 1
        self.state_counts[str(state)] += 1
        self.path_counts[selected.path.name] += 1
        self.profile_counts[selected.profile.name] += 1
        stopped = float(ego_speed) < 0.2
        if stopped:
            self.total_stop_duration += self.dt
        unnecessary = bool(stopped and selected.metrics.hard_safe and
                           selected.profile.kind == "stop" and level < LEVEL_TAKEOVER)
        if unnecessary:
            self.unnecessary_stop_duration += self.dt
            if not self._unnecessary_active:
                self.unnecessary_stop_events += 1
                self._unnecessary_active = True
        else:
            self._unnecessary_active = False
        if selected.path.lane_change and selected.path.name != self._last_path:
            self.lane_change_count += 1
        self._last_path = selected.path.name

    def summary(self):
        return {
            "baseline_potential_conflict_events": self.baseline_conflicts.events,
            "selected_potential_conflict_events": self.selected_conflicts.events,
            "lane_change_count": self.lane_change_count,
            "total_stop_duration_s": round(self.total_stop_duration, 3),
            "unnecessary_stop_events": self.unnecessary_stop_events,
            "unnecessary_stop_duration_s": round(self.unnecessary_stop_duration, 3),
            "level_frame_counts": dict(self.level_counts),
            "state_frame_counts": dict(self.state_counts),
            "path_frame_counts": dict(self.path_counts),
            "profile_frame_counts": dict(self.profile_counts),
        }



try:
    from .physical_geometry import box_gap, path_yaws, sample_path, bounded_progress, curvature_path
    from .road_policy import connected_reference, validate_road, sample_polyline
except ImportError:
    from physical_geometry import box_gap, path_yaws, sample_path, bounded_progress, curvature_path
    from road_policy import connected_reference, validate_road, sample_polyline

TRUSTRISK_FREEZE_20260911 = True

class MultiLevelDecisionManager(object):
    def __init__(self, config=None):
        cfg = dict(config or {})
        cfg.setdefault('decision_dt', 0.2)
        cfg.setdefault('prediction_dt', 0.2)
        cfg.setdefault('prediction_start_at_zero', 0)
        self._base___init__(cfg)
        if self.prediction_start_at_zero:
            raise ValueError('Prediction contract requires first sample at future_dt')
        self._physical_predictions = []
        self._follow_candidate = None
        self._release_source_since = None
        self._paused_since = None
        self._tie_last_side = 'right'
        self._decision_max_speed = float(cfg.get('max_speed', 8.0))
        if not all(np.isfinite(value) and value > 0 for value in
                   (self.decision_dt,self.planner_dt,self.prediction_dt,
                    self.emergency_deceleration,self.comfortable_deceleration,self._decision_max_speed)):
            raise ValueError('positive finite time steps, braking rates and maximum speed required')
        self._last_final_reason = ''
        self._applied = None
        self._route_reference = None
        self._nominal_curvature = None
        self._nominal_steer = 0.
        self._route_recovery = None
        self._confirmed_blocker = None

    def _validate_semantic_thresholds(self):
        clearance_order = (
            self.l0_min_clearance >= self.l1_min_clearance >=
            self.safe_clearance >= self.admissible_clearance >=
            self.collision_clearance)
        ttc_order = (
            self.l0_min_ttc >= self.l1_min_ttc >=
            self.safe_ttc >= self.admissible_ttc >= 0.0)
        risk_order = (
            0.0 <= self.l0_max_risk <= self.l1_max_risk <=
            self.safe_risk <= self.admissible_risk)
        if self.blocker_hold_clear_frames < 1:
            raise ValueError(
                "TRUSTRISK_BLOCKER_HOLD_CLEAR_FRAMES must be >= 1")
        ghost_vru_order = (
            self.vru_l1_tte >= self.vru_l2_tte > 0.0 and
            self.emergency_deceleration >= self.l2_max_deceleration >=
            self.comfortable_deceleration > 0.0 and
            self.vru_side_monitor_width >= self.vru_swept_half_width > 0.0)
        blocker_order = (
            0.0 <= self.blocker_confirm_time <= 2.0 and
            self.blocker_forward_range > 0.0 and
            self.blocker_stationary_speed >= 0.0 and
            self.blocker_crossing_lateral_speed >= 0.0 and
            self.blocker_clear_time_threshold > 0.0 and
            self.blocker_lane_confirm_frames >= 1 and
            self.blocker_path_extension > 0.0)
        if not (clearance_order and ttc_order and risk_order and
                ghost_vru_order and blocker_order):
            raise ValueError(
                "Invalid TrustRisk semantic threshold order: require "
                "L0 >= L1 >= preferred >= admissible >= collision for "
                "clearance/TTC; L0 <= L1 <= preferred <= admissible for "
                "risk; VRU L1_TTE >= L2_TTE; emergency_deceleration >= "
                "L2_max_deceleration >= comfortable_deceleration; and "
                "side_monitor_width >= swept_half_width; blocker confirmation <= 2s")

    @staticmethod
    def _normalize_waypoints(waypoints):
        path = np.asarray(waypoints, dtype=np.float32)
        if path.ndim != 2 or path.shape[1] < 2:
            raise ValueError("waypoints must have shape [N, 2+]")
        path = path[:, :2]
        if path.shape[0] < 2:
            raise ValueError("at least two waypoints are required")
        return path

    def _planner_to_trustrisk(self, waypoints):
        """Convert V2Xverse planner-native waypoints to TrustRisk geometry.

        V2Xverse trains ``future_waypoints`` in a local frame whose first
        coordinate is lateral/right and whose vehicle-forward direction is
        negative on the second coordinate. TrustRisk geometry is always
        [right, +forward].
        """
        path = self._normalize_waypoints(waypoints).copy()
        if self.planner_coord_order == "right_negative_forward":
            path[:, 1] *= -1.0
        return path

    def _trustrisk_to_planner(self, waypoints):
        """Convert TrustRisk [right,+forward] waypoints back to planner frame."""
        path = self._normalize_waypoints(waypoints).copy()
        if self.planner_coord_order == "right_negative_forward":
            path[:, 1] *= -1.0
        return path

    @staticmethod
    def _arc_length(path):
        segments = np.linalg.norm(np.diff(np.asarray(path), axis=0), axis=1)
        return np.concatenate([np.zeros(1, dtype=np.float32), np.cumsum(segments)])

    @staticmethod
    def _resample_by_progress(path, progress):
        path = np.asarray(path, dtype=np.float32)
        arc = MultiLevelDecisionManager._arc_length(path)
        total = float(arc[-1])
        if total < 1e-5:
            return path.copy()
        target = np.clip(np.asarray(progress, dtype=np.float32), 0.0, 1.0) * total
        x = np.interp(target, arc, path[:, 0])
        y = np.interp(target, arc, path[:, 1])
        return np.stack([x, y], axis=1).astype(np.float32)

    @staticmethod
    def _quintic_blend(tau):
        tau = np.clip(np.asarray(tau, dtype=np.float32), 0.0, 1.0)
        return 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5

    @staticmethod
    def _actor_attr(prediction, names, default=None):
        for name in names:
            if hasattr(prediction, name):
                value = getattr(prediction, name)
                if value is not None:
                    return value
        return default

    def _actor_type(self, prediction):
        metadata = getattr(prediction, 'metadata', {}) or {}
        if metadata.get('number_of_wheels') == 2:
            return 'bicycle'
        return self._base__actor_type(prediction)

    def _actor_radius(self, prediction, actor_type=None):
        explicit = self._actor_attr(
            prediction, ("radius", "safety_radius", "collision_radius"), None)
        if explicit is not None:
            try:
                return max(0.1, float(explicit))
            except (TypeError, ValueError):
                pass
        resolved_type = actor_type or self._actor_type(prediction)
        return {
            "vehicle": self.vehicle_radius,
            "pedestrian": self.pedestrian_radius,
            "bicycle": self.bicycle_radius,
        }.get(resolved_type, self.unknown_radius)

    def _normalize_coordinate_order(self, points):
        arr = np.asarray(points, dtype=np.float32)[..., :2]
        if self.coord_order == "forward_right":
            arr = arr[..., [1, 0]]
        elif self.coord_order != "right_forward":
            raise ValueError("TRUSTRISK_COORD_ORDER must be right_forward or forward_right")
        return arr

    def _prediction_positions(self, prediction):
        positions = self._actor_attr(prediction, ("positions", "trajectory"), None)
        if positions is None:
            return np.empty((0, 2), dtype=np.float32)
        arr = np.asarray(positions, dtype=np.float32)
        if arr.ndim == 3:
            mode = int(self._actor_attr(prediction, ("selected_mode",), 0) or 0)
            mode = min(max(mode, 0), arr.shape[0] - 1)
            arr = arr[mode]
        if arr.ndim != 2 or arr.shape[1] < 2:
            return np.empty((0, 2), dtype=np.float32)
        return self._normalize_coordinate_order(arr)


    def _prediction_actor_id(self, prediction):
        value = self._actor_attr(prediction, ("actor_id", "track_id", "id"), None)
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return value

    def _carla_current_state(self, prediction, ego_actor):
        # Track IDs from a detector must never be treated as CARLA actor IDs.
        if self.runtime_mode != 'oracle':
            return None
        source = str(getattr(prediction, 'source', ''))
        if source not in ('carla_oracle', 'oracle_ground_truth'):
            return None
        return self._base__carla_current_state(
            prediction, ego_actor)

    def _current_position(self, prediction, actor_path, ego_actor=None):
        prediction_first = (actor_path[0].copy() if actor_path.shape[0]
                            else np.zeros(2, dtype=np.float32))
        carla_state = self._carla_current_state(prediction, ego_actor)
        if carla_state is not None:
            position = np.asarray(carla_state["local"], dtype=np.float32)
            return position, {
                "source": "carla_actor",
                "carla_type_id": carla_state["type_id"],
                "world_xyz": carla_state["world_xyz"],
                "prediction_first": prediction_first,
                "alignment_error": float(np.linalg.norm(position - prediction_first)),
                "physical_radius": carla_state.get(
                    "physical_radius", float("nan")),
                "occupancy_lateral_radius": carla_state.get(
                    "occupancy_lateral_radius", float("nan")),
                "lane_key": carla_state.get("lane_key"),
                "lane_width": carla_state.get("lane_width", float("nan")),
                "lane_center_offset": carla_state.get(
                    "lane_center_offset", float("nan")),
                "lane_lateral_half_extent": carla_state.get(
                    "lane_lateral_half_extent", float("nan")),
                "lane_fully_contained": carla_state.get(
                    "lane_fully_contained", False),
                "lane_is_junction": carla_state.get(
                    "lane_is_junction", False),
                "actor_speed": carla_state.get("actor_speed", float("nan")),
                "true_lateral_velocity": carla_state.get(
                    "true_lateral_velocity", float("nan")),
                "true_forward_velocity": carla_state.get(
                    "true_forward_velocity", float("nan")),
            }

        # Only accept explicitly local current fields. Generic position/location
        # may be world coordinates and are deliberately excluded.
        value = self._actor_attr(prediction, ("current_position", "current_xy"), None)
        if value is not None:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
            if arr.size >= 2:
                position = self._normalize_coordinate_order(arr[:2])
                return position, {
                    "source": "prediction_current_local",
                    "carla_type_id": "",
                    "world_xyz": (float("nan"),) * 3,
                    "prediction_first": prediction_first,
                    "alignment_error": float(np.linalg.norm(position - prediction_first)),
                    "physical_radius": float("nan"),
                    "actor_speed": float("nan"),
                    "true_lateral_velocity": float("nan"),
                    "true_forward_velocity": float("nan"),
                }
        if actor_path.shape[0] == 0:
            position = np.zeros(2, dtype=np.float32)
        elif self.prediction_start_at_zero:
            position = actor_path[0].copy()
        elif actor_path.shape[0] >= 2:
            position = (actor_path[0] - (actor_path[1] - actor_path[0])).astype(np.float32)
        else:
            position = actor_path[0].copy()
        return position, {
            "source": "prediction_path_fallback",
            "carla_type_id": "",
            "world_xyz": (float("nan"),) * 3,
            "prediction_first": prediction_first,
            "alignment_error": float(np.linalg.norm(position - prediction_first)),
            "physical_radius": float("nan"),
            "actor_speed": float("nan"),
            "true_lateral_velocity": float("nan"),
            "true_forward_velocity": float("nan"),
        }

    def _prediction_confidence(self, prediction):
        value = self._actor_attr(prediction, ("confidence", "score", "probability"), 1.0)
        try:
            return min(max(float(value), 0.05), 1.0)
        except (TypeError, ValueError):
            return 1.0

    def _prediction_uncertainty(self, prediction):
        value = self._actor_attr(prediction, ("uncertainty", "sigma", "std"), 0.0)
        try:
            arr = np.asarray(value, dtype=np.float32)
            return float(np.nanmean(np.abs(arr))) if arr.size else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _region(point):
        right = float(point[0])
        forward = float(point[1])
        side = "center"
        if right < -1.0:
            side = "left"
        elif right > 1.0:
            side = "right"
        longitudinal = "front" if forward >= 0.0 else "rear"
        return longitudinal if side == "center" else longitudinal + "_" + side

    @staticmethod
    def _project_point_to_path(point, path):
        point = np.asarray(point, dtype=np.float32)[:2]
        path = np.asarray(path, dtype=np.float32)[:, :2]
        segments = path[1:] - path[:-1]
        seg_len_sq = np.sum(segments * segments, axis=1)
        arc = MultiLevelDecisionManager._arc_length(path)
        best_distance = float("inf")
        best_s = 0.0
        best_index = 0
        for index in range(segments.shape[0]):
            if seg_len_sq[index] < 1e-8:
                ratio = 0.0
                projection = path[index]
            else:
                ratio = float(np.dot(point - path[index], segments[index]) / seg_len_sq[index])
                ratio = min(max(ratio, 0.0), 1.0)
                projection = path[index] + ratio * segments[index]
            distance = float(np.linalg.norm(point - projection))
            if distance < best_distance:
                best_distance = distance
                best_s = float(arc[index] + ratio * math.sqrt(max(float(seg_len_sq[index]), 0.0)))
                best_index = index
        return best_s, best_distance, best_index

    def _candidate_at_prediction_times(self, waypoints, steps):
        path = self._normalize_waypoints(waypoints)
        planner_times = np.concatenate([
            np.zeros(1, dtype=np.float32),
            np.arange(1, path.shape[0] + 1, dtype=np.float32) * float(self.planner_dt),
        ])
        planner_points = np.vstack([np.zeros((1, 2), dtype=np.float32), path])
        if self.prediction_start_at_zero:
            prediction_times = np.arange(steps, dtype=np.float32) * float(self.prediction_dt)
        else:
            prediction_times = np.arange(1, steps + 1, dtype=np.float32) * float(self.prediction_dt)
        x = np.interp(prediction_times, planner_times, planner_points[:, 0])
        y = np.interp(prediction_times, planner_times, planner_points[:, 1])
        return np.stack([x, y], axis=1).astype(np.float32)

    def _local_to_world(self, points, transform):
        points = np.asarray(points, dtype=np.float32)
        location = transform.location
        forward = transform.get_forward_vector()
        try:
            right = transform.get_right_vector()
            right_x, right_y = float(right.x), float(right.y)
        except AttributeError:
            right_x, right_y = -float(forward.y), float(forward.x)
        world = []
        for right_value, forward_value in points:
            world.append([
                float(location.x) + right_x * float(right_value) + float(forward.x) * float(forward_value),
                float(location.y) + right_y * float(right_value) + float(forward.y) * float(forward_value),
            ])
        return np.asarray(world, dtype=np.float32)

    def _world_to_local(self, points, transform):
        points = np.asarray(points, dtype=np.float32)
        location = transform.location
        forward = transform.get_forward_vector()
        try:
            right = transform.get_right_vector()
            right_x, right_y = float(right.x), float(right.y)
        except AttributeError:
            right_x, right_y = -float(forward.y), float(forward.x)
        dx = points[:, 0] - float(location.x)
        dy = points[:, 1] - float(location.y)
        local_right = dx * right_x + dy * right_y
        local_forward = dx * float(forward.x) + dy * float(forward.y)
        return np.stack([local_right, local_forward], axis=1).astype(np.float32)

    @staticmethod
    def _lane_type_is_driving(waypoint):
        text = str(getattr(waypoint, "lane_type", None)).lower()
        return "driving" in text or text.endswith(".1")

    @staticmethod
    def _lane_key(waypoint):
        if waypoint is None:
            return None
        return (
            getattr(waypoint, "road_id", None),
            getattr(waypoint, "section_id", None),
            getattr(waypoint, "lane_id", None),
        )

    @staticmethod
    def _lane_marking_info(waypoint, side):
        """Return a conservative CARLA lane-boundary permission diagnostic.

        CARLA exposes both a geometric marking type (Solid/Broken/...) and a
        directional ``lane_change`` permission.  The latter is authoritative
        when present because mixed markings such as SolidBroken are
        side-dependent.  If the permission field is unavailable, only a pure
        broken marking is treated as passable; solid/mixed/unknown boundaries
        are rejected by default.
        """
        marking = None
        if waypoint is not None:
            marking = (getattr(waypoint, "left_lane_marking", None)
                       if side == "left" else
                       getattr(waypoint, "right_lane_marking", None))
        if marking is None:
            return {
                "allowed": None,
                "reason": "marking_missing",
                "type": "missing",
                "lane_change": "missing",
            }

        lane_change_value = getattr(marking, "lane_change", None)
        marking_type_value = getattr(marking, "type", None)
        lane_change_text = (
            "missing" if lane_change_value is None
            else str(lane_change_value).lower())
        marking_type_text = (
            "missing" if marking_type_value is None
            else str(marking_type_value).lower())

        explicit_allowed = bool(
            lane_change_value is not None and
            (("both" in lane_change_text) or (side in lane_change_text)))
        explicit_forbidden = bool(
            lane_change_value is not None and
            ("none" in lane_change_text or lane_change_text.endswith(".0")))
        has_solid = "solid" in marking_type_text
        has_broken = "broken" in marking_type_text
        pure_solid = bool(has_solid and not has_broken)

        # A pure Solid/SolidSolid boundary is never crossed, even if an
        # inconsistent map export claims LaneChange.Both. Mixed SolidBroken /
        # BrokenSolid markings are side-dependent, so their directional CARLA
        # lane_change permission is authoritative.
        if pure_solid:
            allowed = False
            reason = "pure_solid_marking_forbids"
        elif explicit_allowed:
            allowed = True
            reason = "lane_change_permission_allows"
        elif explicit_forbidden:
            allowed = False
            reason = "lane_change_permission_forbids"
        else:
            # Fallback only when CARLA did not provide a directional enum.
            if has_broken and not has_solid:
                allowed = True
                reason = "broken_marking_allows"
            elif has_solid:
                allowed = False
                reason = "mixed_marking_without_direction_forbids"
            else:
                allowed = None
                reason = "marking_permission_unknown"

        return {
            "allowed": allowed,
            "reason": reason,
            "type": marking_type_text,
            "lane_change": lane_change_text,
        }

    def _lane_boundary_allows(self, waypoint, side):
        info = self._lane_marking_info(waypoint, side)
        if info["allowed"] is True:
            return True, info
        if info["allowed"] is False:
            return False, info
        # Unknown/missing boundary metadata is always unsafe.  Blocker bypass
        # is permitted only when a legal lane boundary is positively proven.
        return False, info

    @staticmethod
    def _direction_dot(source_wp, target_wp):
        source = source_wp.transform.get_forward_vector()
        target = target_wp.transform.get_forward_vector()
        return (float(source.x) * float(target.x) +
                float(source.y) * float(target.y))

    @staticmethod
    def _adjacent_lateral_offset(source_wp, target_wp):
        source_loc = source_wp.transform.location
        target_loc = target_wp.transform.location
        try:
            right = source_wp.transform.get_right_vector()
            right_x, right_y = float(right.x), float(right.y)
        except AttributeError:
            forward = source_wp.transform.get_forward_vector()
            right_x, right_y = -float(forward.y), float(forward.x)
        dx = float(target_loc.x) - float(source_loc.x)
        dy = float(target_loc.y) - float(source_loc.y)
        return dx * right_x + dy * right_y

    def _adjacent_lane_valid(self, source_wp, target_wp, side):
        if target_wp is None:
            return False, "target_lane_missing", {}
        if not self._lane_type_is_driving(target_wp):
            return False, "target_lane_not_driving", {
                "target_lane_type": str(getattr(target_wp, "lane_type", None))}
        direction_dot = self._direction_dot(source_wp, target_wp)
        if direction_dot < self.topology_target_direction_dot:
            return False, "target_lane_wrong_direction:{:.2f}<{:.2f}".format(
                direction_dot, self.topology_target_direction_dot), {
                    "direction_dot": direction_dot}
        lateral = self._adjacent_lateral_offset(source_wp, target_wp)
        if side == "left" and lateral >= -0.20:
            return False, "target_lane_not_on_left:{:.2f}".format(lateral), {
                "lateral_offset": lateral}
        if side == "right" and lateral <= 0.20:
            return False, "target_lane_not_on_right:{:.2f}".format(lateral), {
                "lateral_offset": lateral}
        return True, "ok", {
            "direction_dot": float(direction_dot),
            "lateral_offset": float(lateral),
            "target_lane_key": self._lane_key(target_wp),
        }

    @staticmethod
    def _waypoint_is_junction(waypoint):
        try:
            return bool(getattr(waypoint, "is_junction", False))
        except Exception:
            return False

    @staticmethod
    def _junction_identity(waypoint):
        """Return CARLA's physical junction id when the API exposes it.

        Road/connector ids are intentionally *not* used as a fallback: a
        single physical junction may contain several connector road ids.  A
        missing junction id therefore means "identity unavailable", not
        "different junction".
        """
        if waypoint is None:
            return None
        try:
            if not bool(getattr(waypoint, "is_junction", False)):
                return None
        except Exception:
            return None
        try:
            junction = waypoint.get_junction()
            junction_id = getattr(junction, "id", None)
            if junction_id is not None:
                return int(junction_id)
        except Exception:
            pass
        return None

    @staticmethod
    def _waypoint_lane_width(waypoint, default_width):
        try:
            width = float(getattr(waypoint, "lane_width", default_width))
        except Exception:
            width = float(default_width)
        if not np.isfinite(width) or width <= 0.1:
            width = float(default_width)
        return width

    @staticmethod
    def _make_carla_location(x, y, z=0.0):
        if carla is None:
            return None
        return carla.Location(x=float(x), y=float(y), z=float(z))

    def _junction_evidence(self, carla_map, current_wp, raw_world, transform):
        if self._waypoint_is_junction(current_wp):
            return True, "current_waypoint_junction"
        if raw_world is None or len(raw_world) == 0:
            return False, "no_junction_evidence"
        origin = np.array([
            float(transform.location.x),
            float(transform.location.y),
        ], dtype=np.float32)
        points = np.vstack([origin[None, :], np.asarray(raw_world, dtype=np.float32)])
        arc = self._arc_length(points)
        for index in range(1, points.shape[0]):
            if float(arc[index]) > self.junction_fallback_scan_distance:
                break
            location = self._make_carla_location(
                points[index, 0], points[index, 1], float(transform.location.z))
            if location is None:
                break
            try:
                waypoint = carla_map.get_waypoint(location, project_to_road=True)
            except Exception:
                waypoint = None
            if waypoint is not None and self._waypoint_is_junction(waypoint):
                return True, "planner_enters_junction"
        return False, "no_junction_evidence"

    def _current_waypoint_and_transform(self, ego_actor):
        if ego_actor is None:
            return None, None, None, "ego_actor_missing"
        try:
            world = ego_actor.get_world()
            carla_map = world.get_map()
            transform = ego_actor.get_transform()
            current_wp = carla_map.get_waypoint(
                transform.location, project_to_road=True)
        except Exception as exc:
            return None, None, None, "map_query_failed:{}".format(exc)
        if current_wp is None:
            return carla_map, transform, None, "current_waypoint_missing"
        return carla_map, transform, current_wp, "ok"

    def _ego_in_junction(self, ego_actor):
        """Return True only while the ego is physically inside a junction.

        Normal planner turning does not grant lateral-control authority.  This
        helper is used only to require a short controlled stop before a
        persistent-blocker bypass inside the junction.
        """
        _, _, current_wp, _ = self._current_waypoint_and_transform(ego_actor)
        return bool(current_wp is not None and self._waypoint_is_junction(current_wp))

    def _update_passive_lane_topology_snapshot(self, ego_actor):
        """Observe lane legality without acquiring any control authority.

        This method may mutate only topology-diagnostic/cache fields. It does
        not touch state, level, lane-change locks, HOLD, throttle/steer/brake,
        pending bypass confirmation, or manoeuvre commitment.
        """
        carla_map, transform, current_wp, reason = (
            self._current_waypoint_and_transform(ego_actor))
        if current_wp is None:
            self._lane_topology_diag = {
                "status": reason, "left": "unknown", "right": "unknown"}
            return self._lane_topology_snapshot
        if self._waypoint_is_junction(current_wp):
            # Freeze the *last non-junction* legality snapshot at the moment
            # the ego enters this physical junction.  The snapshot is only an
            # observation; binding it to a junction never changes control.
            junction_key = self._junction_identity(current_wp)
            snapshot = self._lane_topology_snapshot
            bind_status = "junction_keep_last_prejunction_snapshot"
            if snapshot is not None:
                bound_key = snapshot.get("junction_key")
                if bound_key is None and junction_key is not None:
                    snapshot["junction_key"] = junction_key
                    snapshot["junction_entry_frame_time"] = float(
                        self._current_frame_time)
                    snapshot["junction_entry_x"] = float(
                        transform.location.x)
                    snapshot["junction_entry_y"] = float(
                        transform.location.y)
                    bind_status = "junction_bound_prejunction_snapshot"
                elif (bound_key is not None and junction_key is not None and
                      bound_key != junction_key):
                    # Fail closed later in _cached_prejunction_lane_pair().
                    bind_status = "junction_snapshot_identity_mismatch"
            self._lane_topology_diag = {
                "status": bind_status,
                "junction_key": junction_key,
                "snapshot_junction_key": (
                    snapshot.get("junction_key") if snapshot else None),
                "left": (snapshot or {}).get(
                    "sides", {}).get("left", {}).get("reason", "unknown"),
                "right": (snapshot or {}).get(
                    "sides", {}).get("right", {}).get("reason", "unknown"),
            }
            return self._lane_topology_snapshot
        if not self._lane_type_is_driving(current_wp):
            self._lane_topology_diag = {
                "status": "current_lane_not_driving",
                "left": "unknown", "right": "unknown"}
            return self._lane_topology_snapshot

        sides = {}
        for side in ("left", "right"):
            boundary_allowed, boundary = self._lane_boundary_allows(
                current_wp, side)
            try:
                target_wp = (current_wp.get_left_lane()
                             if side == "left" else current_wp.get_right_lane())
            except Exception:
                target_wp = None
            valid, valid_reason, target_diag = self._adjacent_lane_valid(
                current_wp, target_wp, side)
            diag = dict(boundary)
            diag.update(target_diag)
            if not boundary_allowed:
                allowed = False
                side_reason = (
                    "boundary_forbids_change:{}:type={}:perm={}".format(
                        boundary.get("reason"), boundary.get("type"),
                        boundary.get("lane_change")))
            elif not valid:
                allowed = False
                side_reason = valid_reason
            else:
                allowed = True
                side_reason = "legal_adjacent_driving_lane"
            sides[side] = {
                "allowed": bool(allowed),
                "reason": str(side_reason),
                "target_wp": target_wp if allowed else None,
                "target_lane_key": self._lane_key(target_wp) if allowed else None,
                "boundary": diag,
            }

        forward = current_wp.transform.get_forward_vector()
        loc = transform.location
        self._lane_topology_snapshot = {
            "source_wp": current_wp,
            "source_lane_key": self._lane_key(current_wp),
            "x": float(loc.x),
            "y": float(loc.y),
            "forward": (float(forward.x), float(forward.y)),
            "frame_time": float(self._current_frame_time),
            # Bound only after the ego actually enters a physical junction.
            "junction_key": None,
            "sides": sides,
        }
        self._lane_topology_diag = {
            "status": "updated_nonjunction",
            "left": sides["left"]["reason"],
            "right": sides["right"]["reason"],
        }
        return self._lane_topology_snapshot

    def _cached_prejunction_lane_pair(self, current_wp, transform, side):
        snapshot = self._lane_topology_snapshot
        if not snapshot:
            return None, None, {}, "no_passive_prejunction_snapshot"
        dx = float(transform.location.x) - float(snapshot.get("x", 0.0))
        dy = float(transform.location.y) - float(snapshot.get("y", 0.0))
        distance = math.hypot(dx, dy)
        if distance > self.topology_snapshot_max_distance:
            return None, None, {}, (
                "prejunction_snapshot_too_far:{:.2f}>{:.2f}".format(
                    distance, self.topology_snapshot_max_distance))
        # Do not compare the *current junction connector heading* with the
        # pre-junction lane heading.  A legal route may turn 90 degrees inside
        # an intersection, and CARLA may also project the ego to a rotating
        # connector.  That heading comparison caused valid cached lanes to be
        # rejected as "wrong_direction".  Snapshot relevance is instead bound
        # to the physical junction identity plus spatial freshness; the target
        # topology itself is still direction-checked against the planner path
        # in _build_topology_lane_path().
        current_junction_key = self._junction_identity(current_wp)
        snapshot_junction_key = snapshot.get("junction_key")
        if (current_junction_key is not None and
                snapshot_junction_key is not None and
                current_junction_key != snapshot_junction_key):
            return None, None, {}, (
                "prejunction_snapshot_wrong_junction:{}!={}".format(
                    snapshot_junction_key, current_junction_key))
        if (current_junction_key is not None and
                snapshot_junction_key is None):
            return None, None, {}, (
                "prejunction_snapshot_not_bound_to_current_junction")

        try:
            current_forward = current_wp.transform.get_forward_vector()
            source_forward = snapshot.get("forward", (0.0, 0.0))
            heading_dot = (
                float(current_forward.x) * float(source_forward[0]) +
                float(current_forward.y) * float(source_forward[1]))
        except Exception:
            heading_dot = float("nan")

        side_info = snapshot.get("sides", {}).get(side, {})
        if not side_info.get("allowed", False):
            return None, None, dict(side_info.get("boundary", {})), (
                "cached_side_unavailable:{}".format(
                    side_info.get("reason", "unknown")))
        source_wp = snapshot.get("source_wp")
        target_wp = side_info.get("target_wp")
        if source_wp is None or target_wp is None:
            return None, None, dict(side_info.get("boundary", {})), (
                "cached_side_missing_waypoint")
        boundary = dict(side_info.get("boundary", {}))
        boundary["snapshot_distance"] = float(distance)
        # Diagnostic only; never a legality gate inside a turning junction.
        boundary["snapshot_heading_dot"] = float(heading_dot)
        boundary["snapshot_junction_key"] = snapshot_junction_key
        return source_wp, target_wp, boundary, "ok_passive_prejunction_snapshot"

    def _build_topology_lane_path(self, raw_path, transform, source_wp,
                                  target_wp, side, generation_source,
                                  boundary_diag, source_to_ego=0.0):
        """Build a lane-change trajectory by following an actual CARLA lane.

        Unlike the previous local-offset fallback, this never declares free
        junction pavement to be a lane.  The target path is obtained by
        traversing the topology of a proven same-direction Driving lane.
        """
        raw_world = self._local_to_world(raw_path, transform)
        raw_with_origin = np.vstack([
            np.zeros((1, 2), dtype=np.float32),
            np.asarray(raw_path, dtype=np.float32),
        ])
        raw_arc = self._arc_length(raw_with_origin)[1:]
        if raw_arc.size == 0:
            return None, "empty_planner_path"

        lane_width = self._waypoint_lane_width(
            source_wp, self.junction_fallback_default_lane_width)
        lane_width = float(np.clip(
            lane_width, self.junction_fallback_min_lane_width,
            self.junction_fallback_max_lane_width))
        signed_offset = -lane_width if side == "left" else lane_width
        expected_local = np.asarray(raw_path, dtype=np.float32).copy()
        expected_local[:, 0] += float(signed_offset)
        expected_world = self._local_to_world(expected_local, transform)

        cursor = target_wp
        if source_to_ego > 0.25:
            try:
                options = cursor.next(max(float(source_to_ego), 0.5))
            except Exception:
                options = []
            if not options:
                return None, "target_topology_cannot_reach_ego_station"
            ref = expected_world[0]
            cursor = min(options, key=lambda item:
                         (float(item.transform.location.x) - float(ref[0])) ** 2 +
                         (float(item.transform.location.y) - float(ref[1])) ** 2)

        target_world = []
        previous_s = 0.0
        min_direction_dot = 1.0
        for index in range(raw_path.shape[0]):
            step = max(float(raw_arc[index] - previous_s), 0.5)
            if step > 0.:
                try:
                    options = cursor.next(step)
                except Exception:
                    options = []
                if not options:
                    return None, "target_topology_ended"
                ref = expected_world[index]
                legal_options = [item for item in options
                                 if self._lane_type_is_driving(item)]
                if not legal_options:
                    return None, "target_topology_left_driving_lane"
                cursor = min(
                    legal_options,
                    key=lambda item:
                    (float(item.transform.location.x) - float(ref[0])) ** 2 +
                    (float(item.transform.location.y) - float(ref[1])) ** 2)
            previous_s = float(raw_arc[index])

            # Compare the target-lane heading against the local planner
            # tangent.  This prevents a junction branch/turning connector from
            # being mistaken for a parallel bypass lane.
            if index == 0:
                p0 = np.array([float(transform.location.x),
                               float(transform.location.y)], dtype=np.float32)
            else:
                p0 = raw_world[index - 1]
            p1 = raw_world[index]
            delta = p1 - p0
            norm = float(np.linalg.norm(delta))
            if norm > 1e-4:
                tangent = delta / norm
                wp_forward = cursor.transform.get_forward_vector()
                dot = (float(wp_forward.x) * float(tangent[0]) +
                       float(wp_forward.y) * float(tangent[1]))
                min_direction_dot = min(min_direction_dot, dot)
                if dot < self.topology_target_direction_dot:
                    return None, "target_topology_wrong_branch:{:.2f}<{:.2f}".format(
                        dot, self.topology_target_direction_dot)

            target_world.append([
                float(cursor.transform.location.x),
                float(cursor.transform.location.y)])

        target_world = np.asarray(target_world, dtype=np.float32)
        horizon_distance = max(float(raw_arc[-1]), 1.0)
        completion_distance = min(
            max(self.lane_change_completion_distance,
                self.lane_change_min_completion_distance),
            max(self.lane_change_min_completion_distance,
                0.85 * horizon_distance))
        completion_distance = min(completion_distance, horizon_distance)
        tau = np.clip(
            raw_arc / max(completion_distance, 1e-3), 0.0, 1.0)
        blend = self._quintic_blend(tau.astype(np.float32))[:, None]
        blended_world = raw_world * (1.0 - blend) + target_world * blend
        local_path = self._world_to_local(blended_world, transform)

        endpoint_error = float(np.linalg.norm(
            target_world[-1] - raw_world[-1]))
        if endpoint_error > self.route_feasible_max_endpoint_error:
            return None, "target_lane_route_infeasible:{:.2f}".format(endpoint_error)

        target_key = self._lane_key(target_wp)
        path = PathCandidate(
            name=side,
            points=local_path,
            side=side,
            legal=True,
            lane_change=True,
            target_lane_id=getattr(target_wp, "lane_id", None),
            target_lane_key=target_key,
            route_cost=max(
                0.0, endpoint_error /
                max(self.route_feasible_max_endpoint_error, 1e-3)),
            reason="legal_topology_lane:{}".format(generation_source),
        )
        path.completion_distance = float(completion_distance)
        path.generation_source = str(generation_source)
        path.boundary_diag = dict(boundary_diag or {})
        path.topology_diag = {
            "target_lane_key": target_key,
            "min_direction_dot": float(min_direction_dot),
            "source_to_ego": float(source_to_ego),
        }
        return path, (
            "ok_legal_topology:{}:target={}:marking={}:perm={}:dot={:.2f}".format(
                generation_source, target_key,
                path.boundary_diag.get("type", "unknown"),
                path.boundary_diag.get("lane_change", "unknown"),
                float(min_direction_dot)))

    def _build_junction_topology_path(self, raw_path, carla_map, transform,
                                      current_wp, side, trigger_reason):
        if not self.junction_fallback_enabled:
            return None, "{}|fallback_disabled".format(trigger_reason)
        raw_world = self._local_to_world(raw_path, transform)
        has_junction, junction_reason = self._junction_evidence(
            carla_map, current_wp, raw_world, transform)
        if not has_junction:
            return None, "{}|fallback_not_junction".format(trigger_reason)

        # State-invariant rule: never reconstruct legality by walking backward
        # from a stopped junction waypoint and never invent free-space offsets.
        # The only legal source is the passive snapshot observed before entry.
        source_wp, target_wp, boundary, snapshot_reason = (
            self._cached_prejunction_lane_pair(current_wp, transform, side))
        if source_wp is None or target_wp is None:
            return None, "{}|junction_snapshot_reject:{}".format(
                trigger_reason, snapshot_reason)

        ego_xy = np.array([
            float(transform.location.x), float(transform.location.y)],
            dtype=np.float32)
        source_xy = np.array([
            float(source_wp.transform.location.x),
            float(source_wp.transform.location.y)], dtype=np.float32)
        source_to_ego = float(np.linalg.norm(ego_xy - source_xy))
        path, reason = self._build_topology_lane_path(
            raw_path, transform, source_wp, target_wp, side,
            "junction_cached_preanchor:{}".format(junction_reason),
            boundary, source_to_ego=source_to_ego)
        if path is None:
            return None, "{}|junction_topology_reject:{}".format(
                trigger_reason, reason)
        return path, reason

    def _build_lane_change_path(self, raw_path, ego_actor, side):
        if ego_actor is None:
            return None, "ego_actor_missing"
        try:
            world = ego_actor.get_world()
            carla_map = world.get_map()
            transform = ego_actor.get_transform()
            current_wp = carla_map.get_waypoint(
                transform.location, project_to_road=True)
        except Exception as exc:
            return None, "map_query_failed:{}".format(exc)
        if current_wp is None:
            return None, "current_waypoint_missing"

        # Inside a junction, CARLA may omit lateral-neighbour metadata.  In
        # that case legality comes from the nearest pre-junction boundary and
        # the target lane must be proven by CARLA topology.  We never recover
        # a forbidden solid boundary by falling back to free-space offsets.
        if self._waypoint_is_junction(current_wp):
            try:
                direct_target = (current_wp.get_left_lane()
                                 if side == "left" else current_wp.get_right_lane())
            except Exception:
                direct_target = None
            if direct_target is None:
                return self._build_junction_topology_path(
                    raw_path, carla_map, transform, current_wp, side,
                    "target_lane_missing")

            # Even when connector metadata exposes an adjacent lane, crossing
            # legality still comes only from the passive pre-junction snapshot.
            source_anchor, target_anchor, boundary, snapshot_reason = (
                self._cached_prejunction_lane_pair(current_wp, transform, side))
            if source_anchor is None or target_anchor is None:
                return None, "junction_snapshot_reject:{}".format(snapshot_reason)
            valid, valid_reason, _ = self._adjacent_lane_valid(
                current_wp, direct_target, side)
            if not valid:
                return None, "junction_direct_reject:{}".format(valid_reason)
            return self._build_topology_lane_path(
                raw_path, transform, current_wp, direct_target, side,
                "junction_direct_cached_legal", boundary, source_to_ego=0.0)

        # Ordinary road: the current boundary is authoritative.  Solid/no-
        # change markings terminate the candidate immediately; there is no
        # fallback that can bypass the legal restriction.
        boundary_allowed, boundary = self._lane_boundary_allows(current_wp, side)
        if not boundary_allowed:
            return None, "boundary_forbids_change:{}:type={}:perm={}".format(
                boundary.get("reason"), boundary.get("type"),
                boundary.get("lane_change"))

        try:
            target_wp = (current_wp.get_left_lane()
                         if side == "left" else current_wp.get_right_lane())
        except Exception:
            target_wp = None
        valid, valid_reason, target_diag = self._adjacent_lane_valid(
            current_wp, target_wp, side)
        boundary = dict(boundary)
        boundary.update(target_diag)
        if not valid:
            # Outside a junction, missing/non-driving/opposite side means the
            # road itself says that direction is unavailable (curb, shoulder,
            # sidewalk, opposing lane, etc.).  Do not invent a local-offset
            # candidate.
            return None, valid_reason
        return self._build_topology_lane_path(
            raw_path, transform, current_wp, target_wp, side,
            "carla_adjacent_lane", boundary, source_to_ego=0.0)

    def _active_committed_target_side(self):
        """Return the physical side of the currently cached target lane.

        A normal bypass keeps its original side.  During a forward abort back
        to the captured source lane the target is on the opposite side.
        """
        side = self._bypass_executing_side
        if self._lane_change_returning_to_source:
            if side == "left":
                return "right"
            if side == "right":
                return "left"
        return side

    def _build_committed_target_continuation_path(self, raw_path, ego_actor):
        """Build a smooth path to the *cached* target lane, not current+side.

        This is the execution-time counterpart of the target-lane hard anchor.
        The target lane identity is fixed at _commit_manoeuvre().  Even if
        CARLA project_to_road flips the ego from source A to target B while the
        car is still straddling the boundary, this function continues toward B
        instead of asking for B's next left/right neighbour C.
        """
        if (ego_actor is None or raw_path is None or len(raw_path) == 0 or
                self.lane_change_target_lane_key is None):
            return None, "committed_target_input_missing"
        try:
            transform = ego_actor.get_transform()
        except Exception as exc:
            return None, "committed_target_transform_failed:{}".format(exc)

        target_keys = set(self.lane_change_target_forward_keys or [])
        target_keys.add(self.lane_change_target_lane_key)
        anchor_wp, anchor_reason = self._committed_target_anchor_waypoint(
            ego_actor)
        if anchor_wp is None:
            return None, "committed_target_anchor_lost:" + anchor_reason
        # Recovery may legitimately extend the key set across a connector.
        # Re-read it after anchor recovery before enforcing the hard lock.
        target_keys = set(self.lane_change_target_forward_keys or [])
        target_keys.add(self.lane_change_target_lane_key)
        if self._lane_key(anchor_wp) not in target_keys:
            return None, "committed_target_anchor_wrong_topology"

        raw_arr = np.asarray(raw_path, dtype=np.float32)
        raw_with_origin = np.vstack([
            np.zeros((1, 2), dtype=np.float32), raw_arr])
        arc = self._arc_length(raw_with_origin)[1:]
        if arc.size == 0:
            return None, "committed_target_empty_path"

        cursor = anchor_wp
        anchor_local = self._world_to_local(np.asarray([[
            float(anchor_wp.transform.location.x),
            float(anchor_wp.transform.location.y)]], dtype=np.float32),
            transform)[0]
        world_points = []
        previous_s = 0.0
        min_direction_dot = 1.0
        previous_forward = None
        for index, distance in enumerate(arc):
            step = max(float(distance - previous_s), 0.5)
            previous_s = float(distance)
            if index > 0:
                try:
                    options = [item for item in (cursor.next(step) or [])
                               if self._lane_type_is_driving(item) and
                               self._lane_key(item) in target_keys]
                except Exception:
                    options = []
                if not options:
                    return None, "committed_target_topology_lost"
                try:
                    if previous_forward is None:
                        previous_forward = cursor.transform.get_forward_vector()
                    def rank(item):
                        fwd = item.transform.get_forward_vector()
                        return -(float(fwd.x) * float(previous_forward.x) +
                                 float(fwd.y) * float(previous_forward.y))
                    cursor = min(options, key=rank)
                except Exception:
                    cursor = options[0]
            try:
                previous_forward = cursor.transform.get_forward_vector()
            except Exception:
                previous_forward = None
            world_points.append([
                float(cursor.transform.location.x),
                float(cursor.transform.location.y)])

        target_local = self._world_to_local(
            np.asarray(world_points, dtype=np.float32), transform)

        # Smoothly remove the target-centre offset from the current ego origin.
        # Remaining longitudinal transition distance scales with the actual
        # lateral distance still left to the target centre, so a half-finished
        # lane change does not restart a full 8 m transition.
        try:
            lane_width = max(float(getattr(anchor_wp, "lane_width")), 0.5)
        except Exception:
            lane_width = self.junction_fallback_default_lane_width
        remaining_ratio = float(np.clip(
            abs(float(anchor_local[0])) / max(lane_width, 0.5), 0.0, 1.0))
        completion_distance = max(
            self.lane_change_min_completion_distance,
            self.lane_change_completion_distance * remaining_ratio)
        completion_distance = min(
            completion_distance, max(float(arc[-1]), 0.5))
        tau = np.clip(arc / max(completion_distance, 1e-3), 0.0, 1.0)
        blend = self._quintic_blend(tau.astype(np.float32))[:, None]
        # Shift the target lane so its anchor starts at the ego origin, then
        # gradually remove that shift until the path lies exactly on the lane.
        local_path = target_local - (1.0 - blend) * anchor_local[None, :]

        target_key = self.lane_change_target_lane_key
        target_id = self.lane_change_target_lane_id
        side = self._active_committed_target_side() or "keep"
        path = PathCandidate(
            name=side, points=local_path, side=side, legal=True,
            lane_change=True, target_lane_id=target_id,
            target_lane_key=target_key, route_cost=0.0,
            reason="committed_target_continuation")
        path.completion_distance = float(completion_distance)
        path.generation_source = "committed_target_continuation"
        path.boundary_diag = {"reason": "cached_commitment"}
        path.topology_diag = {
            "target_lane_key": target_key,
            "anchor_reason": anchor_reason,
            "remaining_ratio": remaining_ratio,
            "anchor_local": [float(anchor_local[0]), float(anchor_local[1])],
            "min_direction_dot": float(min_direction_dot),
        }
        return path, "ok_committed_target_continuation:{}".format(
            anchor_reason)

    def _committed_target_candidate_state(self, candidates):
        """Separate target-generation loss from a real target-lane conflict."""
        committed = [item for item in candidates
                     if getattr(item.path, "generation_source", "") ==
                     "committed_target_continuation" and
                     self._candidate_matches_lane(
                         item, self.lane_change_target_lane_id,
                         self.lane_change_target_lane_key,
                         self.lane_change_target_forward_keys)]
        if not committed:
            return "missing", None
        safe = [item for item in committed
                if item.moving and item.metrics.admissible_safe]
        if safe:
            preferred = [item for item in safe if item.metrics.preferred_safe]
            pool = preferred if preferred else safe
            selected = min(pool, key=lambda item: (
                0 if item.profile.name == "cruise" else 1, item.cost))
            return "safe", selected
        # Preserve the least-cost generated candidate for diagnostics.  It is
        # never executed unless it passes the ordinary admissibility gate, but
        # retaining it exposes the real target-lane actor/reason instead of the
        # unhelpful generic ``bypass_target_unsafe`` label.
        diagnostic = min(committed, key=lambda item: item.cost)
        return "unsafe", diagnostic

    def _reset_lane_generation_diag(self, gate_reason="not_checked"):
        self._lane_generation_diag = {
            "keep": "ok",
            "left": str(gate_reason),
            "right": str(gate_reason),
        }

    def _keep_path_candidate(self, raw_path):
        path = self._base__keep_path_candidate(raw_path)
        if getattr(self, '_input_nominal_speed', None) is not None:
            path.nominal_speed = self._input_nominal_speed
        return path
    def _generate_keep_trajectory_candidates(self, raw_path):
        keep = self._keep_path_candidate(raw_path)
        return [self._combine_path_profile(keep, profile)
                for profile in self._motion_profiles_for_path(keep)]

    def _generate_lane_trajectory_candidates(self, raw_path, ego_actor,
                                             allowed_sides=('left', 'right')):
        reference = self._route_reference
        if reference is not None:
            raw_path = self._resample_by_progress(np.vstack([np.zeros((1,2)), reference]),
                                                  np.linspace(.1,1.,len(raw_path)))
        items = self._base__generate_lane_trajectory_candidates(
            raw_path, ego_actor, allowed_sides)
        # When local neighbours are unavailable, search forward connectivity
        # for an alternative connector which rejoins the same route corridor.
        # Every step is a real next() edge; no lateral free-space offsets or
        # Euclidean nearest-lane jumps are used inside intersections.
        if not items and reference is not None and self._ego_in_junction(ego_actor):
            now = self._motion_timestamp()
            if now - getattr(self, '_last_connector_search', -1e9) >= 1.:
                self._last_connector_search = now
                self._connector_path = self._search_junction_connector(raw_path, ego_actor)
                self._connector_path_time = now
                self._connector_transform = ego_actor.get_transform()
            path = getattr(self, '_connector_path', None)
            if path is not None and now - self._connector_path_time < 1.:
                # Cache world geometry, transform anew after ego movement.
                world = self._local_to_world(path.points, self._connector_transform)
                local = self._world_to_local(world, ego_actor.get_transform())
                if local[0, 1] >= -.25:
                    fresh = PathCandidate(path.name, local, side=path.side,
                        lane_change=True, target_lane_id=path.target_lane_id,
                        target_lane_key=path.target_lane_key, route_cost=path.route_cost,
                        reason=path.reason)
                    fresh.generation_source = 'route_connected_junction_search'
                    items.extend(self._combine_path_profile(fresh, profile)
                                 for profile in self._motion_profiles_for_path(fresh))
            self._lane_generation_diag['junction_search'] = (
                'connected_candidate' if items else 'no_route_connected_driving_path')
        return items

    def _motion_profiles_for_path(self, path):
        if path.lane_change:
            return [
                MotionProfile("cruise", "cruise", 1.0, comfort_cost=0.4),
                MotionProfile("decel_0.70", "decelerate", 0.70, comfort_cost=0.6),
                # A stopped/near-stopped blocker can leave enough geometric
                # room for a legal lane change while faster profiles are
                # temporarily inadmissible because of target-lane traffic.
                # This cautious receding-horizon step is generated only when
                # the blocker-only lateral gate is open and still undergoes
                # every existing collision, rear-traffic, legality, clearance
                # and forward-room check before it can be selected.
                MotionProfile("decel_0.40", "decelerate", 0.40,
                              comfort_cost=0.8),
            ]
        return [
            MotionProfile("cruise", "cruise", 1.0),
            MotionProfile("decel_0.70", "decelerate", 0.70, comfort_cost=0.3),
            MotionProfile("decel_0.40", "decelerate", 0.40, comfort_cost=0.6),
            MotionProfile("controlled_stop", "stop", 0.20,
                          stop_seconds=2.0, comfort_cost=0.5),
        ]

    def _combine_path_profile(self, path, profile):
        # A profile is a time-indexed physically reachable motion, rather
        # than restarting a quintic acceleration from zero on every tick.
        count = len(path.points)
        times = np.arange(1, count + 1) * self.planner_dt
        source = np.vstack([np.zeros((1, 2)), path.points])
        arc = self._arc_length(source)
        distance = max(float(arc[-1]), 1e-6)
        nominal = min(self._decision_max_speed, getattr(path, 'nominal_speed', distance / max(times[-1], .2)))
        if profile.kind == 'stop':
            target = 0.0
        else:
            target = nominal * profile.end_progress
        target = min(target, getattr(profile, 'speed_cap', float('inf')))
        # Curvature limit also applies to ordinary junction turns, not just
        # explicit lane changes. No instruction to make a U-turn is invented.
        angles = path_yaws(path.points)
        ds = np.maximum(np.diff(arc), .1)
        curvature = np.abs(np.diff(np.r_[0., angles])) / ds
        if np.max(curvature) > 1e-5:
            target = min(target, math.sqrt(2.0 / np.max(curvature)))
        decel = self.emergency_deceleration if profile.name == 'emergency_stop' else self.comfortable_deceleration
        progress = bounded_progress(self._current_ego_speed, target, times,
                                    deceleration=decel, latency=self.response_latency)
        # Extend only to evaluate stopping overshoot, never to manufacture a
        # traversable road: an endpoint overrun is rejected as a moving option.
        xy = np.stack([np.interp(progress, arc, source[:, i]) for i in (0, 1)], -1)
        overrun = progress > distance
        if np.any(overrun):
            tangent = source[-1] - source[-2]
            tangent /= max(np.linalg.norm(tangent), 1e-6)
            xy[overrun] += (progress[overrun] - distance)[:, None] * tangent
        c = TrajectoryCandidate(path, profile, xy.astype(np.float32),
                                min(1., float(progress[-1]) / distance))
        c.command_speed = float(target)
        c.endpoint_overrun = bool(profile.kind != 'stop' and np.any(progress > distance + .05))
        c.physical_profile = True
        bounds=[]
        for accel,braking,latency in ((1.,13.,.2),(8.,decel,0. if target>=self._current_ego_speed else .3)):
            along=bounded_progress(self._current_ego_speed,target,times,
                acceleration=accel,deceleration=braking,latency=latency)
            positions=np.stack([np.interp(along,arc,source[:,i]) for i in (0,1)],-1)
            tangent=source[-1]-source[-2]
            tangent/=max(np.linalg.norm(tangent),1e-6)
            positions+=np.maximum(0.,along-distance)[:,None]*tangent
            bounds.append(positions)
        c.execution_bounds=bounds
        return c

    @staticmethod
    def _side_matches_target(region, side):
        return (side == "left" and "left" in region) or (side == "right" and "right" in region)

    def _actor_relevance(self, actor_path, candidate_path, combined_radius, current_position):
        region = self._region(current_position)
        path_length = float(self._arc_length(candidate_path)[-1])
        enters_corridor = False
        for point in actor_path:
            along_s, lateral, _ = self._project_point_to_path(point, candidate_path)
            if (along_s >= -0.5 and along_s <= path_length + 3.0 and
                    lateral <= self.path_corridor_half_width + combined_radius):
                enters_corridor = True
                break
        rear_only = bool(float(current_position[1]) < self.rear_ignore_forward and
                         float(np.max(actor_path[:, 1])) < 0.5)
        return enters_corridor, rear_only, region

    def _vehicle_path_relevance_radius(self, current_diag, actor_radius,
                                       uncertainty_margin):
        """Return a lateral-only vehicle radius for path relevance.

        The circumscribed radius remains authoritative after a vehicle is
        relevant and collision clearance is evaluated.  It must not be used to
        decide whether a long vehicle in the next lane belongs to the path in
        the first place: doing so turns vehicle length into lateral width.
        """
        lateral_radius = current_diag.get(
            "occupancy_lateral_radius", float("nan"))
        if np.isfinite(lateral_radius) and lateral_radius > 0.0:
            return (float(lateral_radius) + max(0.0, float(uncertainty_margin)),
                    "oriented_vehicle_lateral_extent")
        return (float(actor_radius) + max(0.0, float(uncertainty_margin)),
                "fallback_vehicle_collision_radius")



    def _point_in_occupancy_corridor(self, point, path, actor_radius):
        """Narrow physical lane/path occupancy test used only for blockage.

        Unlike collision relevance this intentionally excludes ego radius and
        uncertainty inflation.  A person standing beside the lane must not be
        labelled a persistent blocker merely because the collision envelope is
        conservative.
        """
        path = np.asarray(path, dtype=np.float32)
        if path.shape[0] >= 2:
            start_vec = path[1] - path[0]
            end_vec = path[-1] - path[-2]
            start_norm = max(float(np.linalg.norm(start_vec)), 1e-6)
            end_norm = max(float(np.linalg.norm(end_vec)), 1e-6)
            start_ext = path[0] - start_vec / start_norm * self.blocker_path_extension
            end_ext = path[-1] + end_vec / end_norm * self.blocker_path_extension
            corridor_path = np.vstack([start_ext[None, :], path, end_ext[None, :]])
        else:
            corridor_path = path
        _, lateral, _ = self._project_point_to_path(point, corridor_path)
        threshold = (self.blocker_occupancy_half_width +
                     max(0.0, float(actor_radius)) +
                     self.blocker_occupancy_margin)
        return bool(lateral <= threshold)

    def _keep_path_lane_topology(self, path, ego_actor):
        """Return map lane keys touched by the current keep path.

        This is only a blocker-classification aid.  Collision and lane-change
        safety continue to use the full geometric envelopes.  Results are
        cached per decision cycle because every motion profile shares a small
        number of path geometries.
        """
        if ego_actor is None:
            return set(), False
        path = np.asarray(path, dtype=np.float32)
        cache_key = id(path)
        cached = self._blocker_path_topology_cache.get(cache_key)
        if cached is not None:
            return cached
        keys = set()
        has_junction = False
        try:
            world = ego_actor.get_world()
            carla_map = world.get_map()
            transform = ego_actor.get_transform()
            world_points = self._local_to_world(path, transform)
            if world_points.shape[0] > 12:
                indices = np.linspace(
                    0, world_points.shape[0] - 1, 12).astype(np.int32)
                world_points = world_points[indices]
            for xy in world_points:
                location = self._make_carla_location(
                    float(xy[0]), float(xy[1]),
                    float(transform.location.z))
                if location is None:
                    continue
                waypoint = carla_map.get_waypoint(
                    location, project_to_road=True)
                if waypoint is None:
                    continue
                keys.add(self._lane_key(waypoint))
                has_junction = bool(
                    has_junction or self._waypoint_is_junction(waypoint))
        except Exception:
            keys = set()
            has_junction = False
        result = (keys, has_junction)
        self._blocker_path_topology_cache[cache_key] = result
        return result

    def _vehicle_keep_path_occupancy(self, current_position, path,
                                     actor_radius, current_diag,
                                     ego_actor):
        """Classify physical keep-path occupancy for a CARLA vehicle.

        Collision safety uses the vehicle's circumscribed radius.  Blockage
        occupancy instead uses its oriented *lateral* half extent.  A topology
        veto then removes a vehicle fully contained in a different, non-
        junction lane.  A straddling/encroaching vehicle remains a blocker.
        """
        lateral_radius = current_diag.get(
            "occupancy_lateral_radius", float("nan"))
        if not np.isfinite(lateral_radius) or lateral_radius <= 0.0:
            lateral_radius = actor_radius
            radius_source = "fallback_collision_radius"
        else:
            lateral_radius = float(lateral_radius)
            radius_source = "oriented_lateral_extent"

        if not self._point_in_occupancy_corridor(
                current_position, path, lateral_radius):
            return (False, lateral_radius,
                    "outside_keep_lateral_footprint:" + radius_source)

        actor_lane_key = current_diag.get("lane_key")
        actor_in_junction = bool(current_diag.get("lane_is_junction", False))
        fully_contained = bool(
            current_diag.get("lane_fully_contained", False))
        path_lane_keys, path_has_junction = self._keep_path_lane_topology(
            path, ego_actor)
        if (actor_lane_key is not None and path_lane_keys and
                actor_lane_key not in path_lane_keys and
                fully_contained and not actor_in_junction and
                not path_has_junction):
            return (False, lateral_radius,
                    "adjacent_lane_vehicle_fully_contained")

        if actor_lane_key is not None and actor_lane_key in path_lane_keys:
            reason = "keep_lane_topology_match"
        elif actor_in_junction or path_has_junction:
            reason = "junction_physical_overlap"
        elif not fully_contained:
            reason = "lane_boundary_encroachment"
        else:
            reason = "physical_overlap_topology_unavailable"
        return True, lateral_radius, reason

    def _time_to_clear_occupancy_path(self, current_position, actor_path,
                                      path, actor_radius):
        if not self._point_in_occupancy_corridor(current_position, path, actor_radius):
            return 0.0
        outside_run = 0
        first_outside_index = None
        for index, point in enumerate(actor_path):
            if self._point_in_occupancy_corridor(point, path, actor_radius):
                outside_run = 0
                first_outside_index = None
                continue
            if outside_run == 0:
                first_outside_index = index
            outside_run += 1
            if outside_run >= 2 or index == actor_path.shape[0] - 1:
                step_index = first_outside_index
                step = (float(step_index) if self.prediction_start_at_zero
                        else float(step_index + 1))
                return step * float(self.prediction_dt)
        return float("inf")

    @staticmethod
    def _first_threshold_ttc(clearances, threshold, prediction_dt,
                             prediction_start_at_zero):
        for index in range(clearances.shape[0]):
            if float(clearances[index]) <= float(threshold):
                step = float(index) if prediction_start_at_zero else float(index + 1)
                return step * float(prediction_dt)
        return float("inf")

    def _motion_timestamp(self):
        return float(self._current_frame_time)

    def _actor_motion_state(self, actor_id, actor_type, current_position,
                            actor_path, **kwargs):
        # Future positions all use THIS frame's axes. Their derivative does
        # not contain ego translation/rotation between different frames.
        if not kwargs.get('trusted_motion', False) and len(actor_path) >= 2:
            velocity = (actor_path[1] - actor_path[0]) / self.prediction_dt
            kwargs.update(measured_lateral_velocity=float(velocity[0]),
                          measured_forward_velocity=float(velocity[1]),
                          measured_speed=float(np.linalg.norm(velocity)),
                          trusted_motion=True)
        return self._base__actor_motion_state(
            actor_id, actor_type, current_position, actor_path, **kwargs)

    def _lane_change_actor_rule(self, actor_type, region, current_right,
                                enters_corridor, min_clearance, warning_ttc,
                                collision_ttc, candidate_side):
        """Return (hard_relevant, hard_violation, rear_soft, reason).

        Rear TTC/clearance thresholds are reserved for rear vehicles that can
        actually conflict with the source/target lane. Front/cross actors use
        the normal collision/admissible semantics and are never evaluated with
        a parameter named lane_change_rear_*.
        """
        is_rear = str(region).startswith("rear")
        if is_rear:
            if actor_type != "vehicle":
                return False, False, 0.0, "lane_change_rear_nonvehicle_soft"
            same_lane = abs(float(current_right)) <= self.rear_same_lane_half_width
            target_side = self._side_matches_target(region, candidate_side)
            hard_relevant = bool(enters_corridor and (same_lane or target_side))
            hard_violation = bool(
                hard_relevant and (
                    float(min_clearance) < self.lane_change_rear_clearance or
                    float(warning_ttc) < self.lane_change_rear_ttc))
            return (hard_relevant, hard_violation, 0.0,
                    "lane_change_target_rear_hard_check" if hard_relevant
                    else "lane_change_unrelated_rear_soft")

        if enters_corridor:
            hard_relevant = True
            if actor_type in ("pedestrian", "bicycle"):
                hard_violation = bool(
                    np.isfinite(collision_ttc) or
                    float(min_clearance) < self.blocker_bypass_vru_clearance)
                return (hard_relevant, hard_violation, 0.0,
                        "lane_change_front_vru_clearance_check")
            hard_violation = bool(
                np.isfinite(collision_ttc) or
                float(min_clearance) <= self.collision_clearance)
            return (hard_relevant, hard_violation, 0.0,
                    "lane_change_front_cross_collision_check")
        return False, False, 0.0, "lane_change_actor_not_in_corridor"

    def _risk_against_actor(self, candidate, prediction, ego_actor=None):
        risk = self._base__risk_against_actor(
            candidate, prediction, ego_actor)
        if risk is None:
            return None
        path = self._prediction_positions(prediction)
        current, _ = self._current_position(prediction, path, ego_actor)
        times, gaps, extent, yaw = self._physical_clearances(candidate, prediction, current)
        risk.actor_type = self._actor_type(prediction)
        ego_extent = self._ego_extent()
        risk.current_clearance = float(box_gap(current, 0., yaw, ego_extent, extent))
        risk.min_clearance = float(np.min(gaps))
        for name, threshold in (('warning_ttc', self.conflict_clearance),
                                ('admissible_ttc', self.admissible_clearance),
                                ('collision_ttc', self.collision_clearance)):
            hits = np.flatnonzero(gaps <= threshold)
            setattr(risk, name, float(times[hits[0]]) if len(hits) else float('inf'))
        risk.min_ttc = risk.admissible_ttc
        # Keep two meanings separate.  The native MotionNet path is the only
        # geometry with direct persistent-blocker/hold authority.  A longer
        # map route reference remains useful when the native stop tensor has
        # collapsed, but a far-lateral point on a future junction branch must
        # not be promoted into a blocker of the vehicle's current corridor.
        # Such route-reference-only occupancy is diagnostic unless the actor
        # is also inside the ego's current straight-ahead physical width.
        native_geometry = np.asarray(candidate.path.points)
        native_geometry = sample_polyline(
            np.vstack([np.zeros((1, 2)), native_geometry]), .4)[1:]
        if len(native_geometry) == 0:
            native_geometry = np.zeros((1, 2))
        native_occupancy = box_gap(
            current - native_geometry, path_yaws(native_geometry), yaw,
            ego_extent, extent)
        native_relevant = bool(
            current[1] > 0 and np.min(native_occupancy) <= .15)

        reference_relevant = False
        straight_reference_fallback = False
        authority_geometry = native_geometry
        if candidate.path.side == 'keep' and self._route_reference is not None:
            reference_geometry = sample_polyline(
                np.vstack([np.zeros((1, 2)), self._route_reference]), .4)[1:]
            if len(reference_geometry) == 0:
                reference_geometry = np.zeros((1, 2))
            reference_occupancy = box_gap(
                current - reference_geometry, path_yaws(reference_geometry),
                yaw, ego_extent, extent)
            reference_relevant = bool(
                current[1] > 0 and np.min(reference_occupancy) <= .15)

            actor_lateral_extent = (
                abs(math.cos(yaw)) * extent[1] +
                abs(math.sin(yaw)) * extent[0])
            straight_ahead_width = (
                ego_extent[1] + actor_lateral_extent +
                self.blocker_occupancy_margin)
            straight_reference_fallback = bool(
                reference_relevant and
                abs(float(current[0])) <= straight_ahead_width)
            if not native_relevant and straight_reference_fallback:
                # Preserve the original zero/short-MotionNet-path safety case
                # for an actor physically straight ahead.  This does not grant
                # authority to a far-lateral future branch.
                authority_geometry = reference_geometry

        risk.native_keep_path_relevant = native_relevant
        risk.route_reference_path_relevant = reference_relevant
        risk.current_path_relevant = bool(
            native_relevant or straight_reference_fallback)
        risk.blocker_occupancy_radius = (abs(math.cos(yaw)) * extent[1] +
                                         abs(math.sin(yaw)) * extent[0])
        if native_relevant:
            risk.blocker_occupancy_reason = 'native_keep_oriented_footprint'
        elif risk.current_path_relevant:
            risk.blocker_occupancy_reason = (
                'straight_ahead_route_reference_fallback')
        elif reference_relevant:
            risk.blocker_occupancy_reason = (
                'far_lateral_route_reference_diagnostic_only')
        else:
            risk.blocker_occupancy_reason = 'not_in_keep_occupancy'
        future_occupancy = box_gap(
            path[:, None, :] - authority_geometry[None, :, :],
            path_yaws(authority_geometry)[None, :], yaw,
            ego_extent, extent)
        occupied = np.min(future_occupancy, axis=1) <= .15
        risk.time_to_clear = float('inf')
        for index in range(len(occupied)):
            if not np.any(occupied[index:]):
                risk.time_to_clear = (index + 1) * self.prediction_dt
                break
        risk.path_relevant = bool(np.min(gaps) <= self.warning_clearance)
        risk.hard_relevant = bool(np.min(gaps) <= self.safe_clearance)
        # A far rear actor is not a veto on forward travel. Actual predicted
        # contact remains hard, including pedestrians during a lane change.
        if risk.region.startswith('rear') and not candidate.path.lane_change:
            risk.hard_relevant = bool(np.min(gaps) <= .15)
        risk.hard_violation = bool(risk.hard_relevant and np.min(gaps) <= 0.)
        risk.max_risk = float(self._prediction_confidence(prediction) * np.max(
            np.exp(np.clip(-gaps / self.risk_sigma - self.time_decay * times, -50, 20))))
        risk.reason = 'physical_swept_footprint'
        return risk

    def _evaluate_candidate(self, candidate, predictions, ego_actor=None):
        self._base__evaluate_candidate(candidate, predictions, ego_actor)
        # Reject non-finite/reversing generated shapes independently of risk.
        p = np.vstack([np.zeros((1, 2)), candidate.waypoints])
        delta = np.diff(p, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        moving = delta[lengths > .15]
        reverse = bool(len(moving) and (moving[0, 1] < -.15 or
                       np.any(np.abs(np.arctan2(moving[:, 0], moving[:, 1])) > 2.0)))
        # The native ``keep`` path is produced by the original V2Xverse
        # planner.  Map projection is ambiguous at overlapping junction roads,
        # and the learned path jitters by centimetres while stopped. scatter-
        # braking every time that diagnostic flips (even with zero actors) made
        # route 3 stop at 7.52% and oscillate L0<->L3.  TrustRisk therefore
        # observes native-path legality but must not turn an uncertain map/body
        # projection into a new emergency.  Strict road enforcement remains on
        # every TrustRisk-authored route recovery and lateral candidate.
        native_keep = bool(
            candidate.path.name == 'keep' and not candidate.path.lane_change)
        if native_keep:
            candidate.road_check = validate_road(
                self, candidate.path.points, ego_actor)
            candidate.road_check = dict(candidate.road_check)
            candidate.road_check['enforced'] = False
            candidate.road_check['policy'] = 'diagnostic_native_keep'
        else:
            candidate.road_check = validate_road(
                self, candidate.path.points, ego_actor)
            if candidate.road_check['ok']:
                candidate.road_check = validate_road(
                    self, candidate.waypoints, ego_actor)
            if (candidate.road_check['ok'] and
                    hasattr(candidate, 'execution_bounds')):
                candidate.road_check = validate_road(
                    self, candidate.execution_bounds[1], ego_actor)
            candidate.road_check = dict(candidate.road_check)
            candidate.road_check['enforced'] = True
            candidate.road_check['policy'] = 'strict_trustrisk_generated'
        static_clear = True
        if candidate.path.lane_change:
            shape = sample_polyline(np.vstack([np.zeros((1,2)),candidate.path.points]), .25)
            for pred in predictions:
                future = self._prediction_positions(pred)
                if len(future)<2 or np.linalg.norm((future[1]-future[0])/self.prediction_dt) > self.blocker_stationary_speed:
                    continue
                current,_ = self._current_position(pred,future,ego_actor)
                extent,yaw = self._extent(pred)
                gaps = box_gap(current-shape,path_yaws(shape),yaw,self._ego_extent(),extent)
                if np.min(gaps) < self.admissible_clearance:
                    static_clear = False
                    candidate.static_path_rejection = self._prediction_actor_id(pred)
                    break
        invalid = (not np.all(np.isfinite(p)) or reverse or
                   (not native_keep and not candidate.road_check['ok']) or
                   not static_clear or not candidate.path.legal or getattr(candidate, 'endpoint_overrun', False))
        if invalid:
            candidate.metrics.admissible_safe = False
            candidate.metrics.preferred_safe = False
            candidate.geometry_rejected = True
        return candidate

    def _candidate_cost(self, candidate):
        metrics = candidate.metrics
        safety_cost = (
            metrics.max_risk +
            max(0.0, self.safe_clearance - metrics.min_clearance) ** 2 +
            (0.0 if not np.isfinite(metrics.min_ttc)
             else 1.0 / max(metrics.min_ttc, 0.2))
        )
        efficiency_cost = 1.0 - candidate.progress_ratio
        stop_cost = candidate.profile.stop_seconds + (
            1.0 if candidate.profile.kind == "stop" else 0.0)
        lane_change_cost = 1.0 if candidate.path.lane_change else 0.0
        total = (
            self.weight_risk * safety_cost +
            self.weight_efficiency * efficiency_cost +
            self.weight_comfort * candidate.profile.comfort_cost +
            self.weight_stop * stop_cost +
            self.weight_lane_change * lane_change_cost +
            self.weight_route * candidate.path.route_cost +
            self.weight_rear_soft * metrics.rear_soft_risk
        )
        if not metrics.hard_safe:
            total += 1.0e4
        elif not metrics.preferred_safe:
            total += 20.0
        candidate.cost_terms = {
            "safety": safety_cost,
            "efficiency": efficiency_cost,
            "comfort": candidate.profile.comfort_cost,
            "stop": stop_cost,
            "lane_change": lane_change_cost,
            "route": candidate.path.route_cost,
            "rear_soft": metrics.rear_soft_risk,
        }
        candidate.cost = float(total)
        return candidate.cost


    def _evaluate_all(self, candidates, predictions, ego_actor=None):
        self._base__evaluate_all(candidates, predictions, ego_actor)
        # Adaptive follow profile fills the large gap between fixed 40% and
        # zero speed, always evaluated against ALL actors before selection.
        if candidates and all(c.path.name == 'keep' for c in candidates):
            base = self._baseline(candidates)
            self._follow_candidate = None
            leads = [a for a in base.metrics.actor_risks if a.current_path_relevant
                     and a.current_forward > 0 and a.forward_velocity > .3
                     and abs(a.lateral_velocity) < .4]
            if leads:
                lead = min(leads, key=lambda a: a.current_forward)
                gap = max(0., lead.current_clearance)
                cap = max(0., min(lead.forward_velocity, (gap - 2.) / 1.5))
                profile = MotionProfile('follow_gap', 'decelerate', 1., comfort_cost=.2)
                profile.speed_cap = cap
                follow_path = PathCandidate('keep', base.path.points.copy(), reason='fresh_follow_gap')
                follow_path.nominal_speed = cap
                follow = self._combine_path_profile(follow_path, profile)
                self._evaluate_candidate(follow, predictions, ego_actor)
                self._candidate_cost(follow)
                candidates.append(follow)
                if follow.command_speed >= .3 and follow.metrics.admissible_safe:
                    self._follow_candidate = follow
            self._route_recovery = None
            if getattr(base, 'geometry_rejected', False) and self._route_reference is not None:
                path = PathCandidate('route_recovery', self._route_reference.copy(), reason='map_connected_legal_recovery')
                path.nominal_speed = min(3., max(1., getattr(base, 'command_speed', 1.)))
                c = self._combine_path_profile(path, MotionProfile('route_recovery','cruise',1.))
                self._evaluate_candidate(c, predictions, ego_actor)
                self._candidate_cost(c)
                candidates.append(c)
                if c.metrics.admissible_safe:
                    self._route_recovery = c
        return candidates

    def _best(self, items):
        if not items:
            return None
        # Resolve genuinely equal costs by alternating sides; never add a
        # standing left preference. The chosen manoeuvre remains committed.
        minimum = min(c.cost for c in items)
        tied = [c for c in items if abs(c.cost - minimum) <= 1e-8]
        return min(tied, key=lambda c: (c.path.side == self._tie_last_side,
                                       c.path.name, c.profile.name))

    def _choose_shadow_moving_candidate(self, candidates):
        """Choose an L3 shadow trajectory without committing manoeuvre state.

        Shadow planning is diagnostic until release confirmation completes.
        It must not start lane-change locks or mutate normal lane-change
        confirmation counters while the emergency controller is still holding.
        """
        if not candidates:
            return None, "no_admissible_moving_candidate"
        return self._best(candidates), "l3_shadow_best_admissible_moving"

    def _release_candidate_signature(self, candidate):
        """Return the geometry identity used by L3 release confirmation."""
        target_key = getattr(candidate.path, "target_lane_key", None)
        return (
            candidate.path.name,
            candidate.path.side,
            bool(candidate.path.lane_change),
            getattr(candidate.path, "target_lane_id", None),
            repr(target_key))

    def _current_lane_identity(self, ego_actor):
        if ego_actor is None:
            return None, None
        try:
            waypoint = ego_actor.get_world().get_map().get_waypoint(
                ego_actor.get_location(), project_to_road=True)
            if waypoint is None:
                return None, None
            return self._lane_key(waypoint), getattr(waypoint, "lane_id", None)
        except Exception:
            return None, None

    def _lane_change_execution_active(self):
        return bool(
            self.lane_change_lock_remaining > 0 and
            self.lane_change_target_lane_id is not None)

    def _candidate_target_forward_keys(self, candidate, ego_actor):
        """Capture target-lane topology without relying on lane_id identity."""
        keys = set()
        if candidate is None:
            return keys
        target_key = getattr(candidate.path, "target_lane_key", None)
        if target_key is not None:
            keys.add(target_key)
        if ego_actor is None:
            return keys
        try:
            world = ego_actor.get_world()
            carla_map = world.get_map()
            transform = ego_actor.get_transform()
            world_points = self._local_to_world(candidate.path.points, transform)
            target_wp = None
            for xy in world_points:
                loc = self._make_carla_location(
                    float(xy[0]), float(xy[1]), float(transform.location.z))
                if loc is None:
                    continue
                wp = carla_map.get_waypoint(loc, project_to_road=True)
                if wp is None:
                    continue
                if target_key is not None and self._lane_key(wp) == target_key:
                    target_wp = wp
                    break
            if target_wp is not None:
                # Seed physical continuity before the first execution frame.
                # This is the actual target waypoint admitted by the legal
                # lane candidate, not a later planner/source projection.
                self._lane_change_last_target_anchor_wp = target_wp
                keys.update(self._forward_reachable_lane_keys(target_wp))
        except Exception:
            pass
        return keys

    def _ego_centered_in_lane(self, ego_actor, waypoint):
        # Missing geometry must not count as physical completion or safe abort.
        try:
            width = float(waypoint.lane_width)
            location = ego_actor.get_location()
            centre = waypoint.transform.location
            right = waypoint.transform.get_right_vector()
            lateral = abs((location.x - centre.x) * right.x +
                          (location.y - centre.y) * right.y)
            return bool(np.isfinite(width + lateral) and width > .1 and lateral <= .35 * width)
        except Exception:
            return False

    def _target_topology_keys(self):
        # Active execution owns the target identity.  This matters during a
        # post-bypass forward rejoin: _post_bypass_* still describes the old
        # temporary lane while lane_change_target_* has already been switched
        # to the source/original lane.
        if self._lane_change_execution_active():
            keys = set(self.lane_change_target_forward_keys or [])
            if self.lane_change_target_lane_key is not None:
                keys.add(self.lane_change_target_lane_key)
            return keys
        keys = set(self._post_bypass_target_forward_keys or [])
        if self._post_bypass_lane_key is not None:
            keys.add(self._post_bypass_lane_key)
        return keys

    def _remember_committed_target_anchor(self, waypoint):
        """Persist and extend only an already-proven committed topology.

        The waypoint object is intentionally retained.  Unlike a frozen lane
        key, it can be advanced with ``next()`` when CARLA changes identifiers
        at a road/section connector.  Reachable keys are extended only from
        this proven target waypoint; no source-lane or planner fallback enters
        the commitment.
        """
        if waypoint is None or not self._lane_type_is_driving(waypoint):
            return
        self._lane_change_last_target_anchor_wp = waypoint
        reachable = self._forward_reachable_lane_keys(waypoint)
        key = self._lane_key(waypoint)
        if key is not None:
            reachable.add(key)
        if self._lane_change_execution_active():
            self.lane_change_target_forward_keys.update(reachable)
        elif self._post_bypass_active:
            self._post_bypass_target_forward_keys.update(reachable)

    def _cached_committed_target_anchor(self, ego_actor):
        """Advance the last target waypoint to the ego's local neighbourhood.

        This recovery is deliberately narrow: candidates must be forward-
        reachable from the last proven target waypoint, close to the ego, and
        directionally consistent with the ego.  It therefore bridges a CARLA
        topology-key transition without inventing a free-space lane or using
        the stale native-planner/source branch.
        """
        cached = self._lane_change_last_target_anchor_wp
        if ego_actor is None or cached is None:
            return None, "target_anchor_cache_missing"
        if not self._lane_type_is_driving(cached):
            return None, "target_anchor_cache_non_driving"
        try:
            ego_transform = ego_actor.get_transform()
            ego_loc = ego_transform.location
            ego_forward = ego_transform.get_forward_vector()
        except Exception as exc:
            return None, "target_anchor_cache_pose_failed:{}".format(exc)

        try:
            lane_width = max(float(getattr(cached, "lane_width")), 0.5)
        except Exception:
            lane_width = self.junction_fallback_default_lane_width
        max_spatial = max(6.0, 2.0 * lane_width)
        max_lateral = max(4.0, 1.25 * lane_width)
        max_behind = max(2.0, 0.75 * lane_width)
        step = 1.5
        max_distance = 24.0

        frontier = [cached]
        visited = set()
        candidates = []
        travelled = 0.0
        while frontier and travelled <= max_distance:
            nxt = []
            for waypoint in frontier:
                try:
                    marker_loc = waypoint.transform.location
                    marker = (
                        self._lane_key(waypoint),
                        round(float(marker_loc.x), 1),
                        round(float(marker_loc.y), 1))
                except Exception:
                    marker = id(waypoint)
                if marker in visited:
                    continue
                visited.add(marker)
                if not self._lane_type_is_driving(waypoint):
                    continue
                try:
                    wp_loc = waypoint.transform.location
                    wp_forward = waypoint.transform.get_forward_vector()
                    dx = float(wp_loc.x) - float(ego_loc.x)
                    dy = float(wp_loc.y) - float(ego_loc.y)
                    forward = (dx * float(ego_forward.x) +
                               dy * float(ego_forward.y))
                    right_x = -float(ego_forward.y)
                    right_y = float(ego_forward.x)
                    lateral = dx * right_x + dy * right_y
                    direction_dot = (
                        float(wp_forward.x) * float(ego_forward.x) +
                        float(wp_forward.y) * float(ego_forward.y))
                    spatial = math.sqrt(dx * dx + dy * dy)
                    if (forward >= -max_behind and
                            abs(lateral) <= max_lateral and
                            spatial <= max_spatial and
                            direction_dot >= 0.25):
                        candidates.append((
                            spatial, abs(forward), -direction_dot, waypoint))
                except Exception:
                    pass
                try:
                    options = waypoint.next(step) or []
                except Exception:
                    options = []
                nxt.extend([item for item in options
                            if self._lane_type_is_driving(item)])
            frontier = nxt
            travelled += step

        if not candidates:
            return None, "target_anchor_cache_not_locally_reachable"
        recovered = min(candidates, key=lambda item: item[:3])[3]
        self._remember_committed_target_anchor(recovered)
        return recovered, "target_anchor_cached_forward_recovery"

    def _committed_target_anchor_waypoint(self, ego_actor):
        """Recover the committed target-lane waypoint without source fallback.

        While the original blocker has not been passed, post-bypass motion must
        stay on the committed target topology.  ``get_waypoint`` may project a
        boundary-straddling ego back to the source lane, so inspect the
        committed-side neighbour as well.  If no target-topology waypoint can
        be recovered, return None: callers must pause/yield rather than follow
        source/planner ``current_wp.next()``.
        """
        if ego_actor is None:
            return None, "target_anchor_ego_missing"
        target_keys = self._target_topology_keys()
        if not target_keys:
            return None, "target_anchor_topology_missing"
        try:
            carla_map = ego_actor.get_world().get_map()
            current = carla_map.get_waypoint(
                ego_actor.get_location(), project_to_road=True)
        except Exception as exc:
            return None, "target_anchor_map_failed:{}".format(exc)
        if current is None:
            return None, "target_anchor_current_wp_missing"
        if self._lane_key(current) in target_keys:
            self._remember_committed_target_anchor(current)
            return current, "target_anchor_current"

        side = self._post_bypass_side or self._active_committed_target_side()
        cursor = current
        # A normal bypass is one adjacent lane.  Two hops make the recovery
        # robust to a boundary projection without opening unrelated branches.
        for _ in range(2):
            try:
                if side == "left":
                    cursor = cursor.get_left_lane()
                elif side == "right":
                    cursor = cursor.get_right_lane()
                else:
                    cursor = None
            except Exception:
                cursor = None
            if cursor is None:
                break
            if (self._lane_type_is_driving(cursor) and
                    self._lane_key(cursor) in target_keys):
                self._remember_committed_target_anchor(cursor)
                return cursor, "target_anchor_adjacent_{}".format(side)
        cached, cached_reason = self._cached_committed_target_anchor(ego_actor)
        if cached is not None:
            return cached, cached_reason
        return None, "target_anchor_not_found:" + cached_reason

    def _physical_lane_change_target_reached(self, ego_actor):
        """Strict target proof: target-only topology + physical lane occupancy."""
        if ego_actor is None or self.lane_change_target_lane_key is None:
            return False
        try:
            waypoint = ego_actor.get_world().get_map().get_waypoint(
                ego_actor.get_location(), project_to_road=True)
            if waypoint is None:
                return False
            current_key = self._lane_key(waypoint)
            target_keys = set(self.lane_change_target_forward_keys or [])
            source_keys = set(self._bypass_source_forward_keys or [])
            topology_reached = bool(
                current_key == self.lane_change_target_lane_key or
                (current_key in target_keys and current_key not in source_keys))
            if not topology_reached:
                return False
            return self._ego_centered_in_lane(ego_actor, waypoint)
        except Exception:
            return False

    def _bypass_completion_clearance(self, raw_path, predictions, ego_actor):
        """Second guard: the reached target lane must clear the original blocker."""
        follow, reason = self._post_bypass_follow_candidate(
            raw_path, predictions, ego_actor, preserve_bypass_topology=True)
        if follow is None:
            return False, None, "target_lane_no_safe_forward:" + reason
        actor_id = self._bypass_executing_actor_id
        risk = self._actor_risk_for_candidate(follow, actor_id)
        if risk is None:
            local, actor_reason = self._carla_actor_local_by_id(actor_id, ego_actor)
            if local is None:
                return True, follow, "blocker_absent:" + actor_reason
            if float(local[1]) < -1.0:
                return True, follow, "blocker_already_behind"
            return False, follow, "blocker_risk_missing_while_ahead"
        clearance = (self.blocker_bypass_vru_clearance
                     if risk.actor_type in ("pedestrian", "bicycle")
                     else self.collision_clearance)
        clear = bool(
            not risk.current_path_relevant and
            not risk.hard_violation and
            float(risk.min_clearance) >= float(clearance))
        if clear:
            return True, follow, "target_lane_clear_of_blocker"
        return False, follow, (
            "target_lane_still_blocked:path={}:clearance={:.2f}/{:.2f}:hard={}".format(
                int(bool(risk.current_path_relevant)), float(risk.min_clearance),
                float(clearance), int(bool(risk.hard_violation))))

    def _bypass_lane_change_required_forward(self, candidate, blocker):
        """Estimate how much forward room is needed to finish the lateral move.

        This is derived from the already generated lane-change geometry, not a
        new hand-tuned distance threshold.  The manoeuvre may start only when
        the blocker lies beyond the point at which most of the lateral shift is
        complete, plus the existing blocker clearance reserve.
        """
        if candidate is None or blocker is None or not candidate.path.lane_change:
            return False, float("inf"), "bypass_feasibility_input_missing"
        points = np.asarray(candidate.path.points, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
            return False, float("inf"), "bypass_feasibility_path_invalid"
        lateral = np.abs(points[:, 0])
        target_lateral = float(np.max(lateral))
        if target_lateral < 0.5:
            return False, float("inf"), "bypass_feasibility_lateral_shift_too_small"
        # 85% of the generated lateral displacement is treated as the point at
        # which the ego is substantially established in the target lane.  This
        # is a geometric completion fraction, not a runtime policy parameter.
        threshold = 0.85 * target_lateral
        indices = np.where(lateral >= threshold)[0]
        index = int(indices[0]) if indices.size else int(points.shape[0] - 1)
        completion_forward = max(0.0, float(points[index, 1]))
        reserve = float(self.blocker_bypass_vru_clearance)
        required = completion_forward + reserve
        available = float(getattr(blocker, "current_forward", float("inf")))
        feasible = bool(np.isfinite(available) and available > required)
        reason = "bypass_forward_room:{:.2f}/{:.2f}".format(available, required)
        return feasible, required, reason

    def _bypass_pause_candidate(self, raw_path, predictions, ego_actor=None):
        return self._controlled_stop_candidate(raw_path, predictions, ego_actor)

    def _bypass_pause_or_emergency(self, raw_path, predictions, baseline,
                                   candidates, ego_actor, ego_speed, reason):
        """Pause a committed lane change; use L3 only for a real immediate hazard."""
        pause = self._bypass_pause_candidate(
            raw_path, predictions, ego_actor=ego_actor)
        immediate = self._immediate_takeover_actor(pause, ego_speed)
        if immediate is not None:
            takeover, takeover_reason = self._takeover_execution(
                raw_path, predictions, baseline, None,
                ego_actor=ego_actor, ego_speed=ego_speed)
            return self._make_result(
                LEVEL_TAKEOVER, STATE_TAKEOVER, "emergency_brake",
                reason + ":immediate:" + takeover_reason,
                takeover, baseline, candidates, [], pause, ego_speed)
        return self._make_result(
            LEVEL_REPLAN, STATE_REPLAN, "bypass_pause",
            reason,
            pause, baseline, candidates,
            [item for item in candidates if item.metrics.admissible_safe],
            pause, ego_speed)

    def _clear_lane_change_execution(self, completed=False, aborted=False):
        # A blocker is recorded as bypassed only after CARLA confirms that the
        # ego actually reached the target lane. Merely issuing left/right is
        # not completion.  Physical completion does NOT immediately hand
        # control back to the native planner: a post-bypass bridge keeps the
        # ego on the temporary lane until the blocker is behind and the
        # planner route is geometrically/topologically re-aligned.
        if completed and not self._lane_change_returning_to_source:
            if self._bypass_executing_actor_id is not None:
                self._bypass_committed_actor_id = self._bypass_executing_actor_id
                self._bypass_committed_side = self._bypass_executing_side
                self._bypass_committed_target_key = self.lane_change_target_lane_key
                self._bypass_committed_target_lane_id = self.lane_change_target_lane_id
                self._post_bypass_active = True
                self._post_bypass_actor_id = self._bypass_executing_actor_id
                self._post_bypass_side = self._bypass_executing_side
                self._post_bypass_lane_key = self.lane_change_target_lane_key
                self._post_bypass_lane_id = self.lane_change_target_lane_id
                self._post_bypass_source_lane_key = self.lane_change_source_lane_key
                self._post_bypass_source_lane_id = self.lane_change_source_lane_id
                self._post_bypass_target_forward_keys = set(
                    self.lane_change_target_forward_keys)
                self._post_bypass_source_forward_keys = set(
                    self._bypass_source_forward_keys)
                self._post_bypass_pass_clear_frames = 0
                self._post_bypass_missing_frames = 0
                self._post_bypass_last_forward = float("inf")
        self.lane_change_target_lane_id = None
        self.lane_change_target_lane_key = None
        self.lane_change_target_forward_keys = set()
        self.lane_change_source_lane_id = None
        self.lane_change_source_lane_key = None
        self.lane_change_completion_pending = False
        self.lane_change_lock_remaining = 0
        self._lane_change_returning_to_source = False
        self._bypass_executing_actor_id = None
        self._bypass_executing_side = None
        self._bypass_source_forward_keys = set()
        if aborted:
            self._lane_change_last_target_anchor_wp = None
        if completed or aborted:
            self.lane_change_cooldown_remaining = self.lane_change_cooldown_frames

    def _commit_manoeuvre(self, candidate, blocker_actor_id=None):
        if candidate is None or not candidate.path.lane_change:
            return
        target_lane_id = candidate.path.target_lane_id
        target_lane_key = getattr(candidate.path, "target_lane_key", None)
        if (self.lane_change_target_lane_id == target_lane_id and
                self.lane_change_target_lane_key == target_lane_key and
                self._lane_change_execution_active()):
            return

        # Capture the physical source lane exactly once, before the first
        # lateral bypass command. It is the only legal abort destination.
        source_key, source_id = self._current_lane_identity(
            self._current_ego_actor)
        if not self._lane_change_execution_active():
            self.lane_change_source_lane_key = source_key
            self.lane_change_source_lane_id = source_id
            self._lane_change_returning_to_source = False
            self._bypass_source_forward_keys = set()
            try:
                source_wp = self._current_ego_actor.get_world().get_map().get_waypoint(
                    self._current_ego_actor.get_location(), project_to_road=True)
                self._bypass_source_forward_keys = self._forward_reachable_lane_keys(
                    source_wp)
            except Exception:
                if source_key is not None:
                    self._bypass_source_forward_keys = set([source_key])

        self.lane_change_target_lane_id = target_lane_id
        self.lane_change_target_lane_key = target_lane_key
        self._lane_change_last_target_anchor_wp = None
        self.lane_change_target_forward_keys = self._candidate_target_forward_keys(
            candidate, self._current_ego_actor)
        self.lane_change_completion_pending = False
        # lock_remaining is now an ownership flag, not a short countdown.
        # It stays positive until completion or an explicit forward abort.
        self.lane_change_lock_remaining = 1
        if blocker_actor_id is not None:
            self._bypass_executing_actor_id = blocker_actor_id
            self._bypass_executing_side = candidate.path.side

    def _clear_post_bypass(self):
        self._post_bypass_active = False
        self._post_bypass_actor_id = None
        self._post_bypass_side = None
        self._post_bypass_lane_key = None
        self._post_bypass_lane_id = None
        self._post_bypass_source_lane_key = None
        self._post_bypass_source_lane_id = None
        self._post_bypass_target_forward_keys = set()
        self._post_bypass_source_forward_keys = set()
        self._lane_change_last_target_anchor_wp = None
        self._post_bypass_pass_clear_frames = 0
        self._post_bypass_missing_frames = 0
        self._post_bypass_last_forward = float("inf")
        self._post_bypass_route_resynced = False
        self._post_bypass_forward_handoff_frames = 0

    def _guarded_forward_handoff_ready(
            self, baseline, planner_target=None, planner_command=None,
            planner_resynced=False):
        """Allow a bounded post-bypass handoff after an explicit route resync.

        CARLA lane identifiers can change across junction connectors, so the
        raw neural path may never pass the strict current-lane topology test
        even after RoutePlanner has safely removed its stale behind-waypoint.
        The fallback remains conservative: it is available only after an
        actual resync, for an ordinary LANEFOLLOW command, with a forward
        native target and an L0-safe baseline for three consecutive frames.
        """
        if bool(planner_resynced):
            self._post_bypass_route_resynced = True

        if not self._post_bypass_route_resynced:
            self._post_bypass_forward_handoff_frames = 0
            return False, "guarded_handoff_wait_route_resync"

        try:
            command_value = int(planner_command)
        except (TypeError, ValueError):
            command_value = None
        if command_value != 4:  # RoadOption.LANEFOLLOW
            self._post_bypass_forward_handoff_frames = 0
            return False, "guarded_handoff_route_command:{}".format(
                command_value)

        target_ok, target_reason = planner_target_is_forward(planner_target)
        if not target_ok:
            self._post_bypass_forward_handoff_frames = 0
            return False, "guarded_handoff_" + target_reason

        if baseline is None or not self._baseline_l0_allowed(baseline):
            self._post_bypass_forward_handoff_frames = 0
            return False, "guarded_handoff_baseline_not_l0"

        self._post_bypass_forward_handoff_frames += 1
        required = 3
        if self._post_bypass_forward_handoff_frames < required:
            return False, "guarded_handoff_confirming:{}/{}:{}".format(
                self._post_bypass_forward_handoff_frames, required,
                target_reason)
        return True, "guarded_handoff_confirmed:{}/{}:{}".format(
            self._post_bypass_forward_handoff_frames, required,
            target_reason)

    def _carla_actor_local_by_id(self, actor_id, ego_actor):
        if self.runtime_mode != 'oracle':
            # v7 uses this only for post-bypass identity tracking. Use the
            # current prediction list, never a numeric CARLA ID lookup.
            for p in self._physical_predictions:
                if self._prediction_actor_id(p) == actor_id:
                    path = self._prediction_positions(p)
                    if len(path):
                        xy, _ = self._current_position(p, path, None)
                        return xy, 'prediction_track_current'
            return None, 'prediction_track_missing'
        return self._base__carla_actor_local_by_id(
            actor_id, ego_actor)

    def _post_bypass_blocker_passed(self, ego_actor):
        """Confirm that the ORIGINAL bypass blocker is physically behind ego.

        Planner handoff is a hard gate.  Two consecutive behind observations
        are required.  A transient CARLA actor-query dropout is NOT pass
        evidence; only three consecutive missing observations count as a
        confirmed gone actor.  This prevents the one-frame
        ``post_bypass_planner_rejoined`` release seen while the blocker was
        still about one metre ahead.
        """
        local, reason = self._carla_actor_local_by_id(
            self._post_bypass_actor_id, ego_actor)
        if local is None:
            self._post_bypass_pass_clear_frames = 0
            self._post_bypass_missing_frames += 1
            missing_required = 3
            if self._post_bypass_missing_frames >= missing_required:
                return True, "blocker_gone_confirmed:{}/{}:{}".format(
                    self._post_bypass_missing_frames, missing_required, reason)
            last = self._post_bypass_last_forward
            last_text = ("inf" if not np.isfinite(last) else "{:.2f}".format(last))
            return False, "blocker_missing_wait:{}/{}:last={}:{}".format(
                self._post_bypass_missing_frames, missing_required,
                last_text, reason)

        self._post_bypass_missing_frames = 0
        forward = float(local[1])
        self._post_bypass_last_forward = forward
        # Continue on the bypass lane until the original blocker is a
        # meaningful distance behind. Reuse the existing VRU clearance rather
        # than introducing another tuning parameter.
        pass_margin = max(2.0, 2.0 * float(self.blocker_bypass_vru_clearance))
        clear_required = 2
        if forward < -pass_margin:
            self._post_bypass_pass_clear_frames += 1
            if self._post_bypass_pass_clear_frames >= clear_required:
                return True, "blocker_behind_clear:{:.2f}/{:.2f}:{}/{}".format(
                    forward, pass_margin, self._post_bypass_pass_clear_frames,
                    clear_required)
            return False, "blocker_behind_confirming:{:.2f}/{:.2f}:{}/{}".format(
                forward, pass_margin, self._post_bypass_pass_clear_frames,
                clear_required)

        self._post_bypass_pass_clear_frames = 0
        return False, "blocker_not_cleared:{:.2f}/{:.2f}".format(
            forward, pass_margin)

    def _forward_reachable_lane_keys(self, current_wp, max_distance=24.0,
                                     step=2.0):
        """Small CARLA-topology reachability set used only for planner handoff."""
        if current_wp is None:
            return set()
        keys = set([self._lane_key(current_wp)])
        frontier = [current_wp]
        visited = set()
        travelled = 0.0
        while frontier and travelled < max_distance:
            nxt = []
            for wp in frontier:
                try:
                    loc = wp.transform.location
                    marker = (self._lane_key(wp),
                              round(float(loc.x), 1),
                              round(float(loc.y), 1))
                except Exception:
                    marker = id(wp)
                if marker in visited:
                    continue
                visited.add(marker)
                try:
                    options = wp.next(step)
                except Exception:
                    options = []
                for item in options or []:
                    if not self._lane_type_is_driving(item):
                        continue
                    key = self._lane_key(item)
                    keys.add(key)
                    try:
                        item_loc = item.transform.location
                        item_marker = (
                            key, round(float(item_loc.x), 1),
                            round(float(item_loc.y), 1))
                    except Exception:
                        item_marker = id(item)
                    if item_marker in visited:
                        continue
                    nxt.append(item)
            frontier = nxt
            travelled += step
        return keys

    def _planner_route_aligned(self, raw_path, ego_actor,
                               planner_target=None):
        """Check whether native planner waypoints are again reachable from ego lane.

        No lateral-distance tuning weight is introduced here.  The test uses
        CARLA lane topology: the first few planner points must project onto the
        current lane or a lane that is forward-reachable from it.  This avoids
        handing control back merely because two curves happen to be spatially
        close at an intersection.
        """
        if planner_target is not None:
            target_ok, target_reason = planner_target_is_forward(
                planner_target)
            if not target_ok:
                return False, target_reason
        if ego_actor is None or raw_path is None or len(raw_path) == 0:
            return False, "planner_alignment_input_missing"
        try:
            world = ego_actor.get_world()
            carla_map = world.get_map()
            transform = ego_actor.get_transform()
            current_wp = carla_map.get_waypoint(
                transform.location, project_to_road=True)
            if current_wp is None:
                return False, "planner_alignment_current_wp_missing"
            reachable = self._forward_reachable_lane_keys(current_wp)
            world_points = self._local_to_world(raw_path, transform)
            sample_count = min(4, world_points.shape[0])
            matched = 0
            checked = 0
            for index in range(sample_count):
                xy = world_points[index]
                location = self._make_carla_location(
                    float(xy[0]), float(xy[1]), float(transform.location.z))
                if location is None:
                    continue
                wp = carla_map.get_waypoint(location, project_to_road=True)
                if wp is None:
                    continue
                checked += 1
                if self._lane_key(wp) in reachable:
                    matched += 1
            if checked == 0:
                return False, "planner_alignment_no_projectable_points"
            required = min(2, checked)
            if matched >= required:
                return True, "planner_forward_topology_aligned:{}/{}".format(
                    matched, checked)
            return False, "planner_not_aligned:{}/{}".format(matched, checked)
        except Exception as exc:
            return False, "planner_alignment_failed:{}".format(exc)

    def _build_current_lane_follow_path(self, raw_path, ego_actor,
                                        preserve_bypass_topology=False):
        """Follow CARLA topology; pre-pass preservation is a HARD constraint."""
        if ego_actor is None or raw_path is None or len(raw_path) == 0:
            return None, "post_bypass_follow_input_missing"
        try:
            world = ego_actor.get_world()
            carla_map = world.get_map()
            transform = ego_actor.get_transform()
            current_wp = carla_map.get_waypoint(
                transform.location, project_to_road=True)
        except Exception as exc:
            return None, "post_bypass_map_failed:{}".format(exc)
        if current_wp is None:
            return None, "post_bypass_current_wp_missing"

        preserve_keys = set()
        anchor_reason = "current_lane"
        if preserve_bypass_topology:
            preserve_keys = self._target_topology_keys()
            if not preserve_keys:
                return None, "post_bypass_target_topology_missing"
            cursor, anchor_reason = self._committed_target_anchor_waypoint(ego_actor)
            if cursor is None:
                return None, "post_bypass_target_anchor_lost:" + anchor_reason
            # Cached forward recovery can extend the hard target topology
            # across a connector; use that refreshed set for path expansion.
            preserve_keys = self._target_topology_keys()
        else:
            cursor = current_wp
        anchor_wp = cursor

        raw_with_origin = np.vstack([
            np.zeros((1, 2), dtype=np.float32),
            np.asarray(raw_path, dtype=np.float32),
        ])
        arc = self._arc_length(raw_with_origin)[1:]
        raw_world = self._local_to_world(raw_path, transform)
        previous_s = 0.0
        world_points = []
        for index, distance in enumerate(arc):
            step = max(float(distance - previous_s), 0.5)
            previous_s = float(distance)
            try:
                options = [item for item in (cursor.next(step) or [])
                           if self._lane_type_is_driving(item)]
            except Exception:
                options = []
            if not options:
                return None, "post_bypass_lane_ended"
            if preserve_bypass_topology:
                preserved = [item for item in options
                             if self._lane_type_is_driving(item) and
                             self._lane_key(item) in preserve_keys]
                # Critical invariant: while the original blocker has not been
                # passed, NEVER fall back to unfiltered current/source-lane
                # options.  Losing the target topology pauses the manoeuvre.
                if not preserved:
                    return None, "post_bypass_target_topology_lost"
                options = preserved
            # Planner geometry is used only to rank branches already admitted
            # by the topology lock.  It can no longer pull a pre-pass bypass
            # back onto the stale source lane.
            ref = raw_world[min(index, raw_world.shape[0] - 1)]
            try:
                prev_f = cursor.transform.get_forward_vector()
                def rank(item):
                    dx = float(item.transform.location.x) - float(ref[0])
                    dy = float(item.transform.location.y) - float(ref[1])
                    fwd = item.transform.get_forward_vector()
                    dot = (float(fwd.x) * float(prev_f.x) +
                           float(fwd.y) * float(prev_f.y))
                    return (dx * dx + dy * dy, -dot)
                cursor = min(options, key=rank)
            except Exception:
                cursor = options[0]
            world_points.append([
                float(cursor.transform.location.x),
                float(cursor.transform.location.y)])

        local = self._world_to_local(
            np.asarray(world_points, dtype=np.float32), transform)
        path = PathCandidate(
            "post_bypass_lane", local, side="keep", legal=True,
            lane_change=False,
            target_lane_id=getattr(anchor_wp, "lane_id", None),
            target_lane_key=self._lane_key(anchor_wp),
            reason="post_bypass_follow_target_anchor" if preserve_bypass_topology
                   else "post_bypass_follow_current_carla_lane")
        path.generation_source = (
            "post_bypass_hard_target_anchor" if preserve_bypass_topology
            else "post_bypass_current_lane_topology")
        return path, "ok:" + anchor_reason

    def _post_bypass_follow_candidate(self, raw_path, predictions, ego_actor,
                                      preserve_bypass_topology=False):
        path, reason = self._build_current_lane_follow_path(
            raw_path, ego_actor,
            preserve_bypass_topology=preserve_bypass_topology)
        if path is None:
            return None, reason
        candidates = [
            self._combine_path_profile(path, profile)
            for profile in self._motion_profiles_for_path(path)
            if profile.kind != "stop"
        ]
        self._evaluate_all(candidates, predictions, ego_actor=ego_actor)
        safe = [item for item in candidates
                if item.moving and item.metrics.admissible_safe]
        if not safe:
            return None, "post_bypass_current_lane_unsafe"
        preferred = [item for item in safe if item.metrics.preferred_safe]
        pool = preferred if preferred else safe
        selected = min(pool, key=lambda item: (
            0 if item.profile.name == "cruise" else 1, item.cost))
        return selected, "post_bypass_follow_current_lane"

    def _post_bypass_yield_actor(self, candidate):
        """Return a forward target-lane actor that should cause an L2 yield.

        This gate is deliberately narrower than general warning logic.  It is
        active only after the ego has established the temporary bypass lane.
        A VRU with TTE=0/path occupancy, or a vehicle physically/predictively
        occupying the committed forward path, causes controlled stop instead
        of continuing cruise until the path becomes L3-unsafe.
        """
        if candidate is None or getattr(candidate, "metrics", None) is None:
            return None, "post_bypass_yield_no_candidate"
        risks = list(getattr(candidate.metrics, "actor_risks", []) or [])
        conflicts = []
        for actor in risks:
            if actor is None or actor.actor_id is None:
                continue
            if actor.region.startswith("rear") or actor.current_forward < -0.3:
                continue
            is_vru = actor.actor_type in ("pedestrian", "bicycle")
            if is_vru:
                if actor.current_forward > self.vru_side_monitor_forward:
                    continue
                tte_zero = bool(
                    np.isfinite(actor.time_to_enter) and
                    actor.time_to_enter <= 0.05)
                occupies_path = bool(actor.current_path_relevant)
                predicted_conflict = bool(
                    actor.path_relevant and
                    (tte_zero or actor.moving_toward_corridor))
                if not (occupies_path or predicted_conflict):
                    continue
            else:
                if actor.current_forward > self.blocker_forward_range:
                    continue
                warning_close = bool(
                    np.isfinite(actor.warning_ttc) and
                    actor.warning_ttc <= self.safe_ttc)
                occupies_path = bool(actor.current_path_relevant)
                predicted_conflict = bool(
                    actor.path_relevant and
                    (actor.hard_relevant or warning_close))
                if not (occupies_path or predicted_conflict):
                    continue
            original = int(actor.actor_id) == int(self._post_bypass_actor_id) \
                if self._post_bypass_actor_id is not None else False
            conflicts.append((
                0 if original else 1,
                0 if actor.hard_violation else 1,
                float(actor.current_forward),
                float(actor.current_clearance),
                actor))
        if not conflicts:
            return None, "post_bypass_yield_path_clear"
        conflicts.sort(key=lambda item: item[:-1])
        actor = conflicts[0][-1]
        kind = "original_blocker" if (
            self._post_bypass_actor_id is not None and
            int(actor.actor_id) == int(self._post_bypass_actor_id)) else "new_actor"
        return actor, "post_bypass_target_conflict:{}:{}:{}".format(
            kind, actor.actor_type, actor.actor_id)

    def _post_bypass_yield_or_emergency(self, raw_path, predictions, baseline,
                                        candidates, ego_actor, ego_speed,
                                        reason):
        """Yield on the committed target lane; use L3 only if collision is immediate."""
        pause = self._bypass_pause_candidate(
            raw_path, predictions, ego_actor=ego_actor)
        immediate = self._immediate_takeover_actor(pause, ego_speed)
        if immediate is not None:
            takeover, takeover_reason = self._takeover_execution(
                raw_path, predictions, baseline, None,
                ego_actor=ego_actor, ego_speed=ego_speed)
            return self._make_result(
                LEVEL_TAKEOVER, STATE_TAKEOVER, "emergency_brake",
                "post_bypass_yield_immediate:" + reason + ":" + takeover_reason,
                takeover, baseline, candidates, [], pause, ego_speed)
        return self._make_result(
            LEVEL_REPLAN, STATE_REPLAN, "post_bypass_yield",
            reason,
            pause, baseline, candidates,
            [item for item in candidates if item.metrics.admissible_safe],
            pause, ego_speed)

    def _post_bypass_return_candidate(self, raw_path, predictions, ego_actor):
        """Find a legal/safe FORWARD rejoin to the original planner/source lane."""
        current_key, current_id = self._current_lane_identity(ego_actor)
        already_source = bool(
            (self._post_bypass_source_lane_key is not None and
             current_key == self._post_bypass_source_lane_key) or
            (current_key is not None and
             current_key in self._post_bypass_source_forward_keys))
        if already_source:
            return None, "already_on_original_lane"

        follow_path, reason = self._build_current_lane_follow_path(
            raw_path, ego_actor)
        if follow_path is None:
            return None, reason
        # A left bypass returns right; a right bypass returns left.  Do not
        # search unrelated lateral directions and do not invent free-space
        # offsets: _build_lane_change_path still enforces CARLA legality.
        side = "right" if self._post_bypass_side == "left" else "left"
        lane_path, lane_reason = self._build_lane_change_path(
            follow_path.points, ego_actor, side)
        if lane_path is None:
            return None, "post_bypass_rejoin_generation:{}".format(lane_reason)
        target_key = getattr(lane_path, "target_lane_key", None)
        target_id = lane_path.target_lane_id
        matches_original = bool(
            (self._post_bypass_source_lane_key is not None and
             target_key == self._post_bypass_source_lane_key) or
            (target_key is not None and
             target_key in self._post_bypass_source_forward_keys))
        if not matches_original:
            return None, "post_bypass_rejoin_not_original_lane"
        candidates = [
            self._combine_path_profile(lane_path, profile)
            for profile in self._motion_profiles_for_path(lane_path)
            if profile.kind != "stop"
        ]
        self._evaluate_all(candidates, predictions, ego_actor=ego_actor)
        safe = [item for item in candidates
                if item.moving and item.metrics.admissible_safe]
        if not safe:
            return None, "post_bypass_original_lane_unsafe"
        preferred = [item for item in safe if item.metrics.preferred_safe]
        pool = preferred if preferred else safe
        selected = min(pool, key=lambda item: (
            0 if item.profile.name == "cruise" else 1, item.cost))
        return selected, "post_bypass_safe_forward_rejoin"

    def _begin_post_bypass_rejoin(self, candidate, ego_actor):
        """Start a FORWARD return to the original lane after passing blocker."""
        if candidate is None or not candidate.path.lane_change or not candidate.moving:
            return False
        target_key = getattr(candidate.path, "target_lane_key", None)
        target_id = candidate.path.target_lane_id
        matches_original = bool(
            (self._post_bypass_source_lane_key is not None and
             target_key == self._post_bypass_source_lane_key) or
            (target_key is not None and
             target_key in self._post_bypass_source_forward_keys))
        if not matches_original:
            return False
        # During this return, the safe abort destination is the temporary
        # bypass lane currently occupied by ego.  If the original lane becomes
        # unsafe halfway through, existing continuity logic drives FORWARD back
        # here; it never reverses.
        current_key, current_id = self._current_lane_identity(ego_actor)
        self.lane_change_source_lane_key = current_key
        self.lane_change_source_lane_id = current_id
        self.lane_change_target_lane_key = target_key
        self.lane_change_target_lane_id = target_id
        self._lane_change_last_target_anchor_wp = None
        self.lane_change_target_forward_keys = self._candidate_target_forward_keys(
            candidate, ego_actor)
        self.lane_change_completion_pending = False
        self.lane_change_lock_remaining = 1
        self._lane_change_returning_to_source = True
        return True

    def _baseline(self, candidates):
        matches = [item for item in candidates
                   if item.path.name == "keep" and item.profile.name == "cruise"]
        if not matches:
            raise RuntimeError("keep+cruise baseline missing")
        return matches[0]

    def _update_lane_change_state(self, ego_actor):
        if self.lane_change_cooldown_remaining > 0:
            self.lane_change_cooldown_remaining -= 1
        if not self._lane_change_execution_active():
            return
        if self._physical_lane_change_target_reached(ego_actor):
            if self._lane_change_returning_to_source:
                self._clear_lane_change_execution(aborted=True)
                return
            # Physical lane assignment is only gate 1. Gate 2 (blocker
            # clearance on the reached lane) runs later in step(), after the
            # current-cycle actor risks have been evaluated.
            self.lane_change_completion_pending = True
        self.lane_change_lock_remaining = max(1, self.lane_change_lock_remaining)

    def _candidate_matches_lane(self, candidate, lane_id, lane_key,
                                allowed_keys=None):
        if candidate is None or not candidate.path.lane_change:
            return False
        candidate_key = getattr(candidate.path, "target_lane_key", None)
        keys = set(allowed_keys or [])
        if lane_key is not None:
            keys.add(lane_key)
        if keys:
            return candidate_key in keys
        return bool(lane_id is not None and
                    candidate.path.target_lane_id == lane_id)

    def _locked_forward_candidate(self, candidates):
        matches = [
            item for item in candidates
            if item.moving and item.metrics.admissible_safe and
            self._candidate_matches_lane(
                item, self.lane_change_target_lane_id,
                self.lane_change_target_lane_key,
                self.lane_change_target_forward_keys)]
        if not matches:
            return None
        preferred = [item for item in matches if item.metrics.preferred_safe]
        pool = preferred if preferred else matches
        # Continue progress when safe; deceleration remains available when the
        # target lane is admissible but not preferred.
        return min(pool, key=lambda item: (
            0 if getattr(item.path, "generation_source", "") ==
                 "committed_target_continuation" else 1,
            0 if item.profile.name == "cruise" else 1,
            item.cost))

    def _lane_change_progress_stage(self, ego_actor):
        """Classify physical progress without adding a tuning parameter.

        ``source`` means CARLA still assigns the ego to the captured source
        topology; ``target_established`` means the strict target-topology gate
        is already satisfied; everything else is ``transitioning``.  This is
        deliberately topology-based rather than a raw lane-id or arbitrary
        percentage threshold.
        """
        if self.lane_change_completion_pending or self._physical_lane_change_target_reached(ego_actor):
            return "target_established"
        current_key, current_id = self._current_lane_identity(ego_actor)
        if self.lane_change_source_lane_key is not None:
            if (current_key == self.lane_change_source_lane_key or
                    (current_key is not None and
                     current_key in self._bypass_source_forward_keys)):
                return "source"
        elif (self.lane_change_source_lane_id is not None and
              current_id == self.lane_change_source_lane_id):
            return "source"
        return "transitioning"

    def _target_established_forward_candidate(self, raw_path, predictions, ego_actor):
        """Continue FORWARD on the committed target topology once mostly in it.

        A rear/side vehicle may make the remaining lateral candidate unsafe
        even though the ego is already physically established on the target
        lane.  In that case the safest action is normally to keep travelling
        forward on that lane, not to cancel the bypass or snap back toward the
        source.  This helper never generates reverse or source-return motion.
        """
        return self._post_bypass_follow_candidate(
            raw_path, predictions, ego_actor, preserve_bypass_topology=True)

    def _choose_safe_candidate(self, safe_candidates, baseline, ego_actor):
        """Choose a non-blocker safety trajectory.

        New lane changes are intentionally *not* initiated here.  Lateral
        control belongs exclusively to the persistent-blocker branch.  The
        only exception is continuation of an already committed lane change.
        """
        if not safe_candidates:
            return None, "none"
        # Non-blocker L2 must preserve motion. A full stop belongs either to
        # the confirmed persistent-blocker branch or to L3 emergency takeover.
        keep_safe = [item for item in safe_candidates
                     if not item.path.lane_change and item.moving]
        lane_safe = [item for item in safe_candidates if item.path.lane_change]
        best_keep = self._best(keep_safe)

        if self.lane_change_lock_remaining > 0 and self.lane_change_target_lane_id is not None:
            locked = [item for item in lane_safe
                      if item.path.target_lane_id == self.lane_change_target_lane_id and
                      (self.lane_change_target_lane_key is None or
                       getattr(item.path, "target_lane_key", None) is None or
                       getattr(item.path, "target_lane_key", None) ==
                       self.lane_change_target_lane_key)]
            if locked:
                return self._best(locked), "continue_locked_lane_change"
            if best_keep is not None:
                return best_keep, "abort_lane_change_to_keep"
            return None, "locked_lane_change_unsafe"
        if best_keep is not None:
            return best_keep, "non_blocker_keep_only"
        return None, "non_blocker_no_keep_candidate"

    @staticmethod
    def _finite_ttc_for_rank(value):
        return float(value) if np.isfinite(value) else 1.0e6

    def _minimum_harm_candidate(self, candidates):
        """Rank unsafe candidates in the correct safety direction.

        Larger hard clearance and TTC are better; lower risk and progress are
        better. A stop is preferred when the safety metrics are tied. This
        prevents ``keep+cruise`` from winning an emergency tie merely because
        the normal efficiency cost favours progress.
        """
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda item: (
                item.metrics.hard_violation_count,
                0 if item.metrics.collision_free else 1,
                -item.metrics.hard_min_clearance,
                -self._finite_ttc_for_rank(
                    item.metrics.hard_min_ttc),
                item.metrics.hard_max_risk,
                item.progress_ratio,
                0 if item.profile.kind == "stop" else 1,
                item.cost,
            ),
        )


    def _dynamic_stop_distance(self, ego_speed):
        speed = max(0.0, float(ego_speed))
        decel = max(self.emergency_deceleration, 0.1)
        return (speed * self.response_latency +
                speed * speed / (2.0 * decel) + self.vru_stop_buffer)

    def _comfortable_stop_distance(self, ego_speed):
        speed = max(0.0, float(ego_speed))
        decel = max(self.comfortable_deceleration, 0.1)
        return (speed * self.response_latency +
                speed * speed / (2.0 * decel) + self.vru_stop_buffer)

    def _emergency_stop_time(self, ego_speed):
        speed = max(0.0, float(ego_speed))
        return (self.response_latency +
                speed / max(self.emergency_deceleration, 0.1))

    def _bypass_space_reserve_distance(self):
        """Forward gap to preserve while hazard type is still being resolved.

        Do not invent a second lane-change distance threshold.  Reuse the
        existing full lateral completion distance and the existing VRU bypass
        clearance.  At the default settings this is 8.0 + 1.5 = 9.5 m.
        The gap is a *stopping target*, never a permission to open the lateral
        gate before persistent-blocker confirmation.
        """
        completion = max(
            float(self.lane_change_completion_distance),
            float(self.lane_change_min_completion_distance))
        return completion + float(self.blocker_bypass_vru_clearance)

    def _manoeuvre_space_brake_trigger_distance(self, ego_speed):
        """Speed-adaptive point at which longitudinal braking should preserve bypass room."""
        speed = max(0.0, float(ego_speed))
        decel = max(float(self.comfortable_deceleration), 0.1)
        braking = speed * float(self.response_latency) + speed * speed / (2.0 * decel)
        return self._bypass_space_reserve_distance() + braking

    def _reserve_space_required_deceleration(self, actor, ego_speed):
        speed = max(0.0, float(ego_speed))
        reserve = self._bypass_space_reserve_distance()
        available = float(actor.current_forward) - reserve - speed * float(self.response_latency)
        if available <= 1e-3:
            return float("inf"), available
        return speed * speed / (2.0 * available), available

    def _reserve_space_stationary_actor(self, actor):
        if actor is None or actor.actor_type not in ("pedestrian", "bicycle", "vehicle"):
            return False
        speed = float(getattr(actor, "actor_speed", float("nan")))
        if not np.isfinite(speed):
            speed = math.hypot(
                float(getattr(actor, "lateral_velocity", 0.0)),
                float(getattr(actor, "forward_velocity", 0.0)))
        if actor.actor_type in ("pedestrian", "bicycle"):
            return bool(
                speed <= self.blocker_stationary_speed and
                not actor.moving_toward_corridor and
                abs(float(actor.lateral_velocity)) < self.blocker_crossing_lateral_speed)
        return bool(speed <= self.blocker_stationary_speed)

    def _reserve_wait_selection(self, blocker, blocker_diag, side_actor, side_level):
        """Select the unresolved actor that may consume future bypass room.

        A side VRU must leave this reserve-only state as soon as the *same*
        actor has been confirmed as a persistent blocker.  Otherwise the
        reserve-stop branch returns before the persistent-blocker branch and
        can deadlock forever even though lateral bypass is now permitted.
        """
        if (blocker is not None and
                not blocker_diag.get("confirmed", False) and
                self._reserve_space_stationary_actor(blocker)):
            return blocker, "blocker_shadow_preserve_bypass_space"

        side_is_same_confirmed_blocker = bool(
            side_actor is not None and
            blocker is not None and
            blocker_diag.get("confirmed", False) and
            blocker.actor_id == side_actor.actor_id)
        if side_is_same_confirmed_blocker:
            return None, "confirmed_blocker_priority_to_bypass"

        if (side_actor is not None and side_level >= LEVEL_REPLAN and
                self._vru_intervention_actor_id == side_actor.actor_id and
                (side_actor.current_path_relevant or
                 self._vru_actor_in_swept_corridor(side_actor)) and
                self._reserve_space_stationary_actor(side_actor)):
            return side_actor, "vru_wait_preserve_bypass_space"

        return None, "none"

    def _reserve_space_stop_candidate(self, raw_path, predictions, actor, ego_actor=None):
        """Stop on the keep path while leaving enough room for a later bypass.

        Used only while a stationary obstacle is waiting for blocker
        confirmation (or when a confirmed blocker cannot yet bypass).  It does
        not generate or commit a lateral path.
        """
        raw = np.asarray(raw_path, dtype=np.float32)
        path = PathCandidate(
            "keep", raw.copy(), side="keep", lane_change=False,
            reason="reserve_manoeuvre_space_keep")
        with_origin = np.vstack([
            np.zeros((1, 2), dtype=np.float32),
            raw,
        ])
        total = float(self._arc_length(with_origin)[-1])
        reserve = self._bypass_space_reserve_distance()
        travel = max(0.0, float(actor.current_forward) - reserve)
        end_progress = (0.0 if total < 1e-5 else
                        min(1.0, max(0.0, travel / total)))
        profile = MotionProfile(
            "reserve_stop", "stop", end_progress,
            stop_seconds=2.0, comfort_cost=0.5)
        candidate = self._combine_path_profile(path, profile)
        self._evaluate_candidate(candidate, predictions, ego_actor=ego_actor)
        self._candidate_cost(candidate)
        candidate.reserve_space_m = reserve
        candidate.reserve_stop_travel_m = travel
        return candidate

    def _reserve_space_decel_candidate(self, candidates, actor, ego_speed):
        """Choose longitudinal deceleration that protects the future bypass gap."""
        moving = [
            item for item in candidates
            if (not item.path.lane_change and item.path.name == "keep" and
                item.profile.kind == "decelerate" and
                item.metrics.admissible_safe)]
        if not moving:
            return None
        required, available = self._reserve_space_required_deceleration(
            actor, ego_speed)
        # When the preserved gap is becoming tight, use the shorter-progress
        # deceleration profile.  Otherwise keep the milder 0.70 profile.
        strong = bool(
            not np.isfinite(required) or
            required >= 0.60 * max(float(self.comfortable_deceleration), 0.1) or
            available <= 0.5)
        preferred_name = "decel_0.40" if strong else "decel_0.70"
        preferred = [item for item in moving if item.profile.name == preferred_name]
        if preferred:
            return min(preferred, key=lambda item: item.cost)
        return min(moving, key=lambda item: item.cost)

    def _vru_actor_in_swept_corridor(self, actor):
        """Return whether a VRU currently occupies the ego swept corridor.

        ``moving_toward_corridor`` is an *approach* descriptor.  Once a
        pedestrian has entered/crossed the lane centre its lateral velocity
        can legitimately flip sign, so that flag may become false even while
        the actor is still physically inside the driving corridor.  Current
        occupancy/path relevance is therefore the authoritative post-entry
        signal.
        """
        if actor is None:
            return False
        if actor.actor_type not in ("pedestrian", "bicycle"):
            return False
        if actor.region.startswith("rear") or actor.current_forward < -0.5:
            return False
        if actor.current_forward > self.vru_side_monitor_forward:
            return False
        lateral_inside = bool(
            abs(float(actor.current_right)) <= self.vru_swept_half_width)
        return bool(
            actor.current_path_relevant or
            (lateral_inside and actor.path_relevant))

    def _find_actor_risk(self, baseline, actor_id):
        if actor_id is None or baseline is None or baseline.metrics is None:
            return None
        for actor in getattr(baseline.metrics, "actor_risks", []) or []:
            if actor.actor_id == actor_id:
                return actor
        return None

    def _vru_release_ready(self, actor):
        """A latched VRU is clear only after physically leaving the corridor.

        Clearing is actor-bound and physical.  Behind the ego is immediately a
        clear observation.  Otherwise the actor must be outside the current
        swept corridor, absent from the current keep occupancy, not predicted
        to re-enter, and free of every hard/admissible conflict.  The broad
        warning ``path_relevant`` flag is deliberately not a veto here: it can
        remain true for a route-reference diagnostic after a stationary actor
        has already left the current corridor.  Requiring lateral
        ``moving_away`` also trapped stationary actors forever.  The caller
        still requires ``release_confirm_frames`` consecutive clear
        observations before dropping the L2 intervention latch.
        """
        if actor is None:
            return True
        if actor.current_forward < -0.5 or actor.region.startswith("rear"):
            return True
        outside_current_corridor = bool(
            abs(float(actor.current_right)) > self.vru_swept_half_width and
            not actor.current_path_relevant)
        no_return_motion = bool(
            not actor.predicted_enters_swept and
            not actor.moving_toward_corridor)
        no_physical_conflict = bool(
            not actor.hard_violation and
            not np.isfinite(actor.admissible_ttc) and
            not np.isfinite(actor.collision_ttc))
        return bool(
            outside_current_corridor and
            no_return_motion and
            no_physical_conflict)

    def _apply_vru_intervention_continuity(self, baseline, level, actor, diag):
        """Prevent unsafe L2->L1 oscillation for the same crossing VRU.

        Activation occurs only after the raw classifier has already decided
        L2/L3.  Afterwards, the same actor retains at least L2 longitudinal
        intervention until it has genuinely cleared the swept corridor for
        ``release_confirm_frames`` cycles.  This does not create lateral
        avoidance and does not force an emergency stop; the normal L3 reserve
        checks remain authoritative.
        """
        raw_level = int(level)
        raw_actor = actor
        diagnostics = dict(diag or {})

        if (raw_actor is not None and
                raw_actor.actor_type in ("pedestrian", "bicycle") and
                raw_level >= LEVEL_REPLAN):
            if self._vru_intervention_actor_id != raw_actor.actor_id:
                self._vru_intervention_actor_id = raw_actor.actor_id
                self._vru_intervention_clear_frames = 0
            self._vru_intervention_last_actor = raw_actor
            diagnostics["continuity"] = "vru_intervention_active"
            return raw_level, raw_actor, diagnostics

        active_id = self._vru_intervention_actor_id
        if active_id is None:
            return raw_level, raw_actor, diagnostics

        active_actor = self._find_actor_risk(baseline, active_id)
        if active_actor is not None:
            self._vru_intervention_last_actor = active_actor

        if self._vru_release_ready(active_actor):
            self._vru_intervention_clear_frames += 1
        else:
            self._vru_intervention_clear_frames = 0

        if self._vru_intervention_clear_frames >= self.release_confirm_frames:
            self._vru_intervention_actor_id = None
            self._vru_intervention_clear_frames = 0
            self._vru_intervention_last_actor = ActorRisk()
            diagnostics["continuity"] = "vru_intervention_released"
            return raw_level, raw_actor, diagnostics

        # A different raw L3 actor may always preempt the latch.  Otherwise
        # keep the original crossing actor at L2 until physical clearance.
        if raw_level >= LEVEL_TAKEOVER and raw_actor is not None:
            return raw_level, raw_actor, diagnostics
        if active_actor is not None:
            diagnostics["reason"] = "side_vru_intervention_continuity_l2"
            diagnostics["continuity"] = "vru_release_pending:{}/{}".format(
                self._vru_intervention_clear_frames,
                self.release_confirm_frames)
            return LEVEL_REPLAN, active_actor, diagnostics

        # Actor temporarily disappeared from the evaluated risk list.  Keep
        # the last identity for the short release window instead of instantly
        # accelerating, but only if a real actor was previously latched.
        last_actor = self._vru_intervention_last_actor
        if last_actor.actor_id == active_id:
            diagnostics["reason"] = "side_vru_intervention_missing_release_pending"
            diagnostics["continuity"] = "vru_release_pending:{}/{}".format(
                self._vru_intervention_clear_frames,
                self.release_confirm_frames)
            return LEVEL_REPLAN, last_actor, diagnostics
        return raw_level, raw_actor, diagnostics

    def _latch_vru_from_executed_level(self, level, baseline):
        """Capture a crossing VRU when generic risk logic already chose L2.

        Some V2Xverse frames reach L2 through the generic keep-path safety
        classifier before ``_side_vru_assessment`` itself crosses its L2
        threshold.  The operational log then correctly shows an L2 decel for
        a pedestrian, but without this hook the next frame could fall back to
        L1 and accelerate.  Latch only a genuinely moving/crossing VRU that is
        also the baseline critical actor; stationary persistent blockers are
        intentionally excluded.
        """
        if int(level) < LEVEL_REPLAN or baseline is None or baseline.metrics is None:
            return
        actor = getattr(baseline.metrics, "critical_actor", None)
        if actor is None or actor.actor_id is None:
            return
        if actor.actor_type not in ("pedestrian", "bicycle"):
            return
        if actor.region.startswith("rear") or actor.current_forward < -0.5:
            return
        crossing_motion = bool(
            actor.side_vru_watch or actor.moving_toward_corridor)
        if not crossing_motion:
            return
        if self._vru_intervention_actor_id == actor.actor_id:
            self._vru_intervention_last_actor = actor
            return
        self._vru_intervention_actor_id = actor.actor_id
        self._vru_intervention_clear_frames = 0
        self._vru_intervention_last_actor = actor

    def _side_vru_assessment(self, baseline, ego_speed):
        """Return (level, actor, diagnostics) for pre-corridor side VRUs.

        L1: VRU is approaching the swept corridor but time/distance are ample.
        L2: proactive controlled braking is possible while emergency reserve
            remains.
        L3: the emergency reserve is already exhausted or collision entry is
            imminent. This decision is made before candidate optimisation.
        """
        emergency_distance = self._dynamic_stop_distance(ego_speed)
        comfortable_distance = self._comfortable_stop_distance(ego_speed)
        reserve_brake_distance = self._manoeuvre_space_brake_trigger_distance(ego_speed)
        stop_time = self._emergency_stop_time(ego_speed)
        best = None
        best_level = 0
        for actor in baseline.metrics.actor_risks:
            if actor.actor_type not in ("pedestrian", "bicycle"):
                continue
            if actor.region.startswith("rear") or actor.current_forward < -0.5:
                continue
            if actor.current_forward > self.vru_side_monitor_forward:
                continue
            if abs(actor.current_right) > self.vru_side_monitor_width:
                continue
            if not (actor.side_vru_watch or actor.path_relevant):
                continue

            in_corridor = self._vru_actor_in_swept_corridor(actor)
            collision_imminent = bool(
                np.isfinite(actor.collision_ttc) and
                actor.collision_ttc <= self.vru_collision_ttc_threshold)
            physical_near = bool(
                abs(actor.current_right) <= self.vru_swept_half_width and
                actor.current_clearance <=
                self.vru_emergency_current_clearance)
            approach_or_inside = bool(
                actor.moving_toward_corridor or in_corridor)
            entry_deadline = bool(
                approach_or_inside and
                (in_corridor or
                 (np.isfinite(actor.time_to_enter) and
                  actor.time_to_enter <= stop_time + self.vru_emergency_margin)) and
                actor.current_forward <= emergency_distance +
                self.l2_reserve_buffer)
            reserve_exhausted = bool(
                approach_or_inside and
                actor.current_forward <= emergency_distance and
                (in_corridor or actor.time_to_enter <= self.vru_l2_tte or
                 actor.predicted_enters_swept))

            if collision_imminent or physical_near or entry_deadline or reserve_exhausted:
                level = LEVEL_TAKEOVER
                reason = "side_vru_emergency_reserve_exhausted"
            elif in_corridor:
                level = LEVEL_REPLAN
                reason = "side_vru_in_corridor_l2"
            elif (actor.moving_toward_corridor and
                  actor.predicted_enters_swept and
                  np.isfinite(actor.time_to_enter) and
                  ((actor.time_to_enter <= self.vru_l2_tte and
                    actor.current_forward <= comfortable_distance) or
                   (actor.time_to_enter <= self.vru_l1_tte and
                    actor.current_forward <= reserve_brake_distance))):
                level = LEVEL_REPLAN
                reason = (
                    "side_vru_manoeuvre_space_l2"
                    if actor.current_forward > comfortable_distance else
                    "side_vru_proactive_l2")
            else:
                level = LEVEL_WARNING
                reason = "side_vru_far_warning"

            urgency = (
                level,
                -actor.current_forward,
                -actor.time_to_enter if np.isfinite(actor.time_to_enter)
                else -1.0e6,
                -abs(actor.current_right))
            if best is None or urgency > best[0]:
                best = (urgency, actor, reason)
                best_level = level

        actor = None if best is None else best[1]
        reason = "none" if best is None else best[2]
        return best_level, actor, {
            "reason": reason,
            "emergency_distance": emergency_distance,
            "comfortable_distance": comfortable_distance,
            "manoeuvre_space_reserve": self._bypass_space_reserve_distance(),
            "reserve_brake_distance": reserve_brake_distance,
            "emergency_stop_time": stop_time,
        }

    def _required_stop_deceleration(self, actor, ego_speed):
        speed = max(0.0, float(ego_speed))
        available = (float(actor.current_forward) - self.vru_stop_buffer -
                     speed * self.response_latency)
        if available <= 1e-3:
            return float("inf"), available
        return speed * speed / (2.0 * available), available

    def _candidate_l2_reserve(self, candidate, actor, ego_speed):
        candidate.vru_hazard_actor_id = actor.actor_id
        if not candidate.metrics.admissible_safe:
            return False
        # Ghost-VRU handling is always longitudinal.  A moving pedestrian or
        # bicycle is never used as a reason to dodge laterally.
        if candidate.path.lane_change or candidate.path.name != "keep":
            return False
        if candidate.profile.kind == "cruise":
            return False

        required, available = self._required_stop_deceleration(actor, ego_speed)
        candidate.required_deceleration = required
        candidate.emergency_reserve_m = (
            available - max(0.0, float(ego_speed)) ** 2 /
            (2.0 * max(self.emergency_deceleration, 0.1)))

        if candidate.profile.kind == "stop":
            profile_capacity = self.l2_max_deceleration
        elif candidate.profile.name == "decel_0.40":
            profile_capacity = self.l2_max_deceleration
        else:
            profile_capacity = self.comfortable_deceleration
        candidate.l2_executable = bool(
            np.isfinite(required) and
            required <= min(profile_capacity, self.l2_max_deceleration) and
            candidate.emergency_reserve_m >= -self.l2_reserve_buffer)
        return candidate.l2_executable

    def _select_side_vru_l2_candidate(self, candidates, actor, ego_speed):
        executable = [
            item for item in candidates
            if item.moving and item.profile.kind != "stop" and
            self._candidate_l2_reserve(item, actor, ego_speed)]
        if not executable:
            return None, "no_l2_candidate_with_emergency_reserve"
        reserve_required, reserve_available = (
            self._reserve_space_required_deceleration(actor, ego_speed))
        protect_manoeuvre_space = bool(
            actor.moving_toward_corridor and actor.predicted_enters_swept and
            actor.current_forward <=
            self._manoeuvre_space_brake_trigger_distance(ego_speed))
        strong_reserve_brake = bool(
            protect_manoeuvre_space and
            (not np.isfinite(reserve_required) or
             reserve_required >= 0.60 * max(float(self.comfortable_deceleration), 0.1) or
             reserve_available <= 0.5))
        priority = (
            {"decel_0.40": 0, "decel_0.70": 1}
            if strong_reserve_brake else
            {"decel_0.70": 0, "decel_0.40": 1})
        selected = min(
            executable,
            key=lambda item: (
                priority.get(item.profile.name, 99),
                item.required_deceleration,
                -item.emergency_reserve_m,
                item.cost))
        return selected, "side_vru_l2_emergency_reserve"

    def _update_l2_hazard_monitor(self, actor):
        """Escalation monitor for a *moving* side VRU only.

        V5.5 treated decreasing ego-relative forward distance as worsening. A
        stationary roadside actor therefore escalated L2->L3 merely because
        ego moved forward.  Escalation now requires genuine inward motion and
        a worsening TTE/collision TTC signal.
        """
        if actor is None:
            self._l2_hazard_actor_id = None
            self._l2_hazard_forward = float("inf")
            self._l2_hazard_tte = float("inf")
            self._l2_hazard_collision_ttc = float("inf")
            self._l2_worsening_count = 0
            return False

        same_actor = actor.actor_id == self._l2_hazard_actor_id
        motion_valid = bool(
            actor.side_vru_watch and actor.moving_toward_corridor)
        tte_worse = bool(
            same_actor and motion_valid and
            np.isfinite(actor.time_to_enter) and
            np.isfinite(self._l2_hazard_tte) and
            actor.time_to_enter < self._l2_hazard_tte - 0.10)
        collision_worse = bool(
            same_actor and motion_valid and
            np.isfinite(actor.collision_ttc) and
            (not np.isfinite(self._l2_hazard_collision_ttc) or
             actor.collision_ttc < self._l2_hazard_collision_ttc - 0.10))
        # Once the same genuinely moving side-VRU has already put the
        # controller in L2, do not rely only on a floating-point delta between
        # two TTE estimates.  On the old Python3.7/NumPy stack used by
        # V2Xverse, the reconstructed previous TTE can differ enough that a
        # physically critical second frame is not tagged as "worsening".
        # An absolute entry-deadline guard keeps the semantics stable across
        # runtimes while still requiring the *same* actor and genuine inward
        # motion.  Stationary roadside actors therefore cannot trip it.
        # TRUSTRISK_PY37_TTE_DEADLINE_FIX
        critical_tte = max(
            0.75, float(self.decision_dt) + float(self.vru_emergency_margin))
        deadline_worse = bool(
            same_actor and motion_valid and
            np.isfinite(actor.time_to_enter) and
            actor.time_to_enter <= critical_tte)
        worsening = bool(tte_worse or collision_worse or deadline_worse)
        self._l2_worsening_count = (
            self._l2_worsening_count + 1 if worsening else 0)
        self._l2_hazard_actor_id = actor.actor_id
        self._l2_hazard_forward = actor.current_forward
        self._l2_hazard_tte = actor.time_to_enter
        self._l2_hazard_collision_ttc = actor.collision_ttc
        return self._l2_worsening_count >= self.l2_worsening_frames

    def _blocker_track_update(self, actor, raw_evidence, kind):
        actor_id = actor.actor_id
        if actor_id is None:
            return 0.0, False
        now = self._motion_timestamp()
        track = self._blocker_tracks.get(actor_id)
        if not raw_evidence:
            if track is not None:
                self._blocker_tracks.pop(actor_id, None)
            return 0.0, False
        if track is None or track.get("kind") != kind:
            track = {"since": now, "last": now, "kind": kind}
            self._blocker_tracks[actor_id] = track
        track["last"] = now
        duration = max(0.0, now - float(track["since"]))
        return duration, duration >= self.blocker_confirm_time

    def _persistent_blocker_assessment(self, baseline, ego_speed, desired_speed=None):
        blocker, diag = self._base__persistent_blocker_assessment(
            baseline, ego_speed, desired_speed)
        self._last_baseline_for_release = baseline
        if blocker is not None and self._follow_candidate is not None:
            # A usable fresh following path takes priority over initiating an
            # overtaking manoeuvre solely because lead speed is below 8 m/s.
            if blocker.forward_velocity > .3 and abs(blocker.lateral_velocity) < .4:
                blocker, diag = None, {'confirmed': False, 'reason': 'safe_follow_available'}
        self._release_stale_source_commitment(baseline, ego_speed)
        self._confirmed_blocker = blocker if diag.get('confirmed', False) else None
        self._confirmed_blocker_diag = diag
        return blocker, diag

    def _actor_risk_for_candidate(self, candidate, actor_id):
        for item in candidate.metrics.actor_risks:
            if item.actor_id == actor_id:
                return item
        return None

    def _blocker_lane_candidate_reject_reason(self, candidate, blocker):
        if not candidate.path.lane_change:
            return "not_lane_change"
        if not candidate.moving:
            return "not_moving"

        candidate_key = getattr(candidate.path, "target_lane_key", None)
        if (self.lane_change_lock_remaining > 0 and
                self.lane_change_target_lane_id is not None):
            same_locked_target = bool(
                candidate.path.target_lane_id == self.lane_change_target_lane_id and
                (self.lane_change_target_lane_key is None or
                 candidate_key is None or
                 candidate_key == self.lane_change_target_lane_key))
            if not same_locked_target:
                return "lane_change_lock_other_target"

        # A single persistent blocker may command one lateral step only AFTER
        # that bypass has physically completed. Continuation while executing is
        # handled by the dedicated execution branch, not by this rule.
        if (self.single_bypass_per_blocker and
                self._bypass_committed_actor_id == blocker.actor_id):
            return "single_step_bypass_completed"

        # Actor centre on one side alone is not a veto: the complete swept
        # trajectory and current legal boundary determine whether it can pass.
        if not candidate.metrics.admissible_safe:
            actor = candidate.metrics.critical_actor
            return "inadmissible:{}:actor={}:reason={}".format(
                candidate.metrics.safety_tier,
                actor.actor_id,
                actor.reason)
        risk = self._actor_risk_for_candidate(candidate, blocker.actor_id)
        if risk is None:
            return "blocker_risk_missing"
        if blocker.actor_type in ("pedestrian", "bicycle"):
            if risk.min_clearance < self.blocker_bypass_vru_clearance:
                return "blocker_clearance:{:.2f}<{:.2f}".format(
                    risk.min_clearance, self.blocker_bypass_vru_clearance)
        return "ok"

    def _choose_blocker_candidate(self, candidates, blocker, blocker_diag,
                                  commit=False, update_confirmation=True):
        # v7 increments confirmation in both shadow and commit calls in one
        # frame. Only the first call in a simulation frame may increment it.
        now = self._motion_timestamp()
        key = (now, blocker.actor_id)
        fresh = key != getattr(self, '_last_confirmation_key', None)
        self._last_confirmation_key = key
        # v7 uses min(cost) directly here, so supply an unbiased stable order.
        ordered = sorted(candidates, key=lambda c: (c.path.side == self._tie_last_side,
                                                    c.path.name, c.profile.name))
        result = self._base__choose_blocker_candidate(
            ordered, blocker, blocker_diag, commit, update_confirmation and fresh)
        if commit and result[0] is not None and result[0].path.lane_change:
            self._tie_last_side = result[0].path.side
        return result

    def _blocker_hold_allowed(self, blocker, blocker_diag, ego_speed):
        if blocker is None or not blocker_diag.get("confirmed", False):
            return False
        if float(ego_speed) > self.blocker_stopped_ego_speed:
            return False
        speed = blocker_diag.get("actor_speed", blocker.actor_speed)
        if blocker.actor_type in ("pedestrian", "bicycle"):
            if np.isfinite(speed) and speed > self.blocker_stationary_speed:
                return False
            if blocker.moving_toward_corridor:
                return False
        return bool(blocker.current_path_relevant)

    def _actor_risk_by_id(self, metrics, actor_id):
        if actor_id is None or metrics is None:
            return None
        for actor in getattr(metrics, "actor_risks", []) or []:
            if actor.actor_id == actor_id:
                return actor
        return None

    def _hold_actor_still_blocks(self, baseline, actor_id,
                                      current_blocker=None,
                                      current_blocker_diag=None):
        """Validate BLOCKED_HOLD against the actor's current front geometry.

        Rear / rear-side traffic is never allowed to keep a forward HOLD alive.
        A hold actor must still be in front of the ego and occupy the current
        keep corridor. This deliberately ignores global/rear-soft minima.
        """
        actor = self._actor_risk_by_id(
            getattr(baseline, "metrics", None), actor_id)
        if actor is None:
            return False, ActorRisk(), "hold_actor_missing"

        # Historical HOLD has no independent braking authority. It only keeps
        # actor identity continuous while the *current cycle* still confirms
        # the same persistent blocker on the original keep path.
        if (current_blocker is None or
                getattr(current_blocker, "actor_id", None) != actor_id):
            return False, actor, "hold_actor_not_current_blocker"
        if not bool((current_blocker_diag or {}).get("confirmed", False)):
            return False, actor, "hold_actor_not_current_confirmed_blocker"
        if str(actor.region).startswith("rear"):
            return False, actor, "hold_actor_now_rear"
        if float(actor.current_forward) <= self.blocker_hold_min_forward:
            return False, actor, "hold_actor_not_ahead"
        if not bool(actor.current_path_relevant):
            return False, actor, "hold_actor_left_keep_corridor"
        if actor.actor_type not in ("pedestrian", "bicycle", "vehicle"):
            return False, actor, "hold_actor_type_not_progress_blocker"
        speed = actor.actor_speed
        if np.isfinite(speed) and speed > self.blocker_stationary_speed:
            return False, actor, "hold_actor_started_moving"
        if bool(actor.moving_toward_corridor):
            return False, actor, "hold_actor_motion_changed"
        if (np.isfinite(actor.time_to_clear) and
                actor.time_to_clear <= self.blocker_clear_time_threshold):
            return False, actor, "hold_actor_clears_soon"
        return True, actor, "hold_actor_still_blocks"

    def _refresh_blocked_hold(self, baseline, current_blocker=None,
                              current_blocker_diag=None):
        """Return BLOCKED_HOLD freshness for the current cycle.

        HOLD is revalidated against the current cycle's confirmed persistent
        blocker. Historical identity cannot independently keep the vehicle
        stopped; rear actors and global soft risk cannot veto release.
        """
        actor_id = self._blocked_hold_actor_id
        if actor_id is None:
            self._blocked_hold_clear_frames = 0
            self._blocked_hold_status = "none"
            self._blocked_hold_last_actor = ActorRisk()
            return {
                "active": False,
                "valid": False,
                "pending_clear": False,
                "released": False,
                "actor_id": None,
                "actor": self._blocked_hold_last_actor,
                "reason": "no_hold_actor",
                "clear_frames": 0,
            }

        valid, actor, reason = self._hold_actor_still_blocks(
            baseline, actor_id, current_blocker, current_blocker_diag)
        self._blocked_hold_last_actor = actor
        if valid:
            self._blocked_hold_clear_frames = 0
            self._blocked_hold_status = "valid"
            return {
                "active": True,
                "valid": True,
                "pending_clear": False,
                "released": False,
                "actor_id": actor_id,
                "actor": actor,
                "reason": reason,
                "clear_frames": 0,
            }

        self._blocked_hold_clear_frames += 1
        if self._blocked_hold_clear_frames >= self.blocker_hold_clear_frames:
            released_id = actor_id
            clear_frames = self._blocked_hold_clear_frames
            self._blocked_hold_actor_id = None
            self._blocked_hold_clear_frames = 0
            self._blocked_hold_status = "released:" + reason
            # Normal L0/L1/L2 classification continues in the same cycle.
            self.release_frames = 0
            self.release_signature = None
            return {
                "active": False,
                "valid": False,
                "pending_clear": False,
                "released": True,
                "actor_id": released_id,
                "actor": actor,
                "reason": reason,
                "clear_frames": clear_frames,
            }

        self._blocked_hold_status = "clear_pending:" + reason
        return {
            "active": True,
            "valid": False,
            "pending_clear": True,
            "released": False,
            "actor_id": actor_id,
            "actor": actor,
            "reason": reason,
            "clear_frames": self._blocked_hold_clear_frames,
        }

    def _immediate_takeover_actor(self, baseline, ego_speed=0.0):
        """Return the front actor requiring immediate takeover, else None.

        Rear actors are intentionally excluded. This helper lets the same
        stationary blocker, once controlled at zero speed, downgrade from L3
        to L2 HOLD while a different/new front hazard can still re-enter L3.
        """
        vru_immediate, vru_actor, _ = self._front_vru_immediate_risk(
            baseline, ego_speed)
        if vru_immediate:
            return vru_actor
        for critical in baseline.metrics.actor_risks:
            if (not critical.hard_relevant or
                    critical.region.startswith("rear")):
                continue
            if (critical.hard_violation and
                    np.isfinite(critical.collision_ttc) and
                    critical.collision_ttc <= self.general_immediate_ttc):
                return critical
            if (critical.current_forward >= -0.3 and
                    abs(critical.current_right) <=
                    self.general_immediate_lateral and
                    critical.current_clearance <
                    self.general_current_clearance and
                    np.isfinite(critical.collision_ttc)):
                return critical
        return None

    def _front_vru_immediate_risk(self, baseline, ego_speed):
        # Only collision TTC/current physical near-field can directly trigger
        # generic VRU L3 here. Warning TTC no longer has emergency semantics.
        candidates = list(baseline.metrics.actor_risks)
        if not candidates:
            candidates = [baseline.metrics.critical_actor,
                          baseline.metrics.closest_front_actor]
        seen = set()
        for actor in candidates:
            key = (actor.actor_id, round(actor.current_right, 2),
                   round(actor.current_forward, 2))
            if key in seen:
                continue
            seen.add(key)
            if actor.actor_type not in ("pedestrian", "bicycle"):
                continue
            if actor.region.startswith("rear") or actor.current_forward < -0.3:
                continue
            if abs(actor.current_right) > self.vru_immediate_lateral:
                continue
            collision_imminent = bool(
                np.isfinite(actor.collision_ttc) and
                actor.collision_ttc <= self.vru_collision_ttc_threshold)
            # Compatibility for externally constructed ActorRisk objects from
            # V5.3 tests/integrations that only populate min_ttc. Runtime V5.4
            # risks always carry explicit warning/admissible/collision TTC.
            legacy_ttc_only = bool(
                not np.isfinite(actor.warning_ttc) and
                not np.isfinite(actor.admissible_ttc) and
                not np.isfinite(actor.collision_ttc) and
                np.isfinite(actor.min_ttc) and
                actor.min_ttc <= self.vru_immediate_ttc and
                actor.min_clearance <= self.vru_immediate_clearance)
            physical_near = bool(
                actor.current_clearance <=
                self.vru_emergency_current_clearance)
            if collision_imminent or legacy_ttc_only or physical_near:
                return True, actor, self._dynamic_stop_distance(ego_speed)
        return False, None, self._dynamic_stop_distance(ego_speed)

    def _baseline_l0_allowed(self, baseline):
        metrics = baseline.metrics
        return bool(
            metrics.preferred_safe and
            metrics.hard_min_clearance >= self.l0_min_clearance and
            metrics.hard_warning_ttc >= self.l0_min_ttc and
            metrics.hard_max_risk <= self.l0_max_risk)

    def _baseline_l1_allowed(self, baseline):
        metrics = baseline.metrics
        return bool(
            metrics.preferred_safe and
            metrics.hard_min_clearance >= self.l1_min_clearance and
            metrics.hard_warning_ttc >= self.l1_min_ttc and
            metrics.hard_max_risk <= self.l1_max_risk)

    def _rear_escape_allowed(self, emergency_stop, shadow_selected):
        if shadow_selected is None or not shadow_selected.moving:
            return False
        if not shadow_selected.metrics.admissible_safe:
            return False
        actor = emergency_stop.metrics.critical_actor
        if not actor.region.startswith("rear"):
            actor = emergency_stop.metrics.global_critical_actor
        if actor.actor_type != "vehicle" or not actor.region.startswith("rear"):
            return False
        if not actor.closing or actor.warning_ttc >= self.rear_emergency_ttc:
            return False
        same_lane = abs(actor.current_right) <= self.rear_same_lane_half_width
        target_lane = (
            shadow_selected.path.side == "left" and "left" in actor.region or
            shadow_selected.path.side == "right" and "right" in actor.region)
        return bool(same_lane or target_lane)

    def _takeover_execution(self, raw_path, predictions, baseline,
                            shadow_selected, ego_actor=None, ego_speed=0.0):
        emergency_stop = self._emergency_stop_candidate(
            raw_path, predictions, ego_actor=ego_actor)
        if self._immediate_takeover_needed(baseline, ego_speed):
            return emergency_stop, "front_immediate_emergency_stop"
        if self._rear_escape_allowed(emergency_stop, shadow_selected):
            return shadow_selected, "extreme_rear_vehicle_ttc_escape"
        return emergency_stop, "hold_stop_until_release_confirmed"

    def _immediate_takeover_needed(self, baseline, ego_speed=0.0):
        return self._immediate_takeover_actor(
            baseline, ego_speed) is not None

    def _classify_level(self, selected, baseline, choose_reason):
        """Apply explicit, mutually exclusive L0-L3 semantics.

        L0: original keep+cruise satisfies strict normal-operation margin.
        L1: original keep+cruise remains preferred/executable, but only a
            far-horizon warning margin is available.
        L2: an admissible intervention trajectory exists and is executed.
        L3: handled before this function when danger is immediate or no
            admissible trajectory exists.
        """
        if selected is None:
            return (
                LEVEL_TAKEOVER,
                STATE_TAKEOVER,
                "emergency_brake",
                "no_admissible_candidate",
            )

        is_original = bool(
            selected.path.name == "keep" and
            selected.profile.name == "cruise"
        )
        if is_original:
            if self._baseline_l0_allowed(baseline):
                return (
                    LEVEL_NORMAL,
                    STATE_NORMAL,
                    "planner",
                    "l0_normal_margin",
                )
            if self._baseline_l1_allowed(baseline):
                return (
                    LEVEL_WARNING,
                    STATE_WARNING,
                    "warning_only",
                    "l1_far_horizon_warning",
                )
            # Defensive invariant guard. The unsafe baseline should have been
            # removed before candidate selection.
            return (
                LEVEL_REPLAN,
                STATE_REPLAN,
                "recommended_trajectory",
                "semantic_guard_unsafe_original_to_l2",
            )

        if selected.path.lane_change:
            return (
                LEVEL_REPLAN,
                STATE_REPLAN,
                "lane_change",
                "l2_safe_lane_change:" + choose_reason,
            )
        if selected.profile.kind == "stop":
            return (
                LEVEL_REPLAN,
                STATE_REPLAN,
                "controlled_stop",
                "l2_controlled_stop:" + choose_reason,
            )
        return (
            LEVEL_REPLAN,
            STATE_REPLAN,
            "recommended_trajectory",
            "l2_safe_replan:" + choose_reason,
        )


    @staticmethod
    def _json_safe(value):
        if hasattr(value, "to_dict") and callable(value.to_dict):
            return MultiLevelDecisionManager._json_safe(value.to_dict())
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, dict):
            return {str(k): MultiLevelDecisionManager._json_safe(v)
                    for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [MultiLevelDecisionManager._json_safe(v) for v in value]
        return value

    def _debug_frame(self, result, ego_speed):
        actor = result.selected_metrics.critical_actor
        candidates = []
        for item in result.candidates:
            candidates.append({
                "name": item.name,
                "collision_free": item.metrics.collision_free,
                "admissible_safe": item.metrics.admissible_safe,
                "preferred_safe": item.metrics.preferred_safe,
                "hardC": item.metrics.hard_min_clearance,
                "warningTTC": item.metrics.hard_warning_ttc,
                "admissibleTTC": item.metrics.hard_admissible_ttc,
                "collisionTTC": item.metrics.hard_collision_ttc,
                "l2_executable": item.l2_executable,
                "emergency_reserve_m": item.emergency_reserve_m,
                "required_deceleration": item.required_deceleration,
                "hardR": item.metrics.hard_max_risk,
                "cost": item.cost,
            })
        return self._json_safe({
            "timestamp": self._current_timestamp,
            "ego_speed": float(ego_speed),
            "ego_actor_id": getattr(self._current_ego_actor, "id", None),
            "level": result.level,
            "state": result.state,
            "mode": result.execution_mode,
            "reason": result.reason,
            "selected": result.selected.name,
            "baseline": result.baseline_metrics.to_dict(),
            "selected_metrics": result.selected_metrics.to_dict(),
            "critical_actor": actor.to_dict(),
            "release": [result.release_safe_frames, result.release_required_frames],
            "candidates": candidates,
        })

    def dump_debug_buffer(self, reason="manual", extra=None):
        self.debug_log_dir.mkdir(parents=True, exist_ok=True)
        actor_id = getattr(self._current_ego_actor, "id", "unknown")
        timestamp = ("none" if self._current_timestamp is None
                     else "{:.3f}".format(float(self._current_timestamp)))
        name = "trustrisk_ego{}_{}_{}.json".format(
            actor_id, timestamp.replace(".", "p"), int(time.time() * 1000))
        path = self.debug_log_dir / name
        payload = {
            "reason": str(reason),
            "created_unix": time.time(),
            "frames": list(self.debug_buffer),
            "extra": self._json_safe(extra or {}),
        }
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(str(temp), str(path))
        self.debug_last_dump_path = str(path)
        return str(path)

    def notify_collision(self, actor_id=None, actor_type=None,
                         location=None, timestamp=None):
        return self.dump_debug_buffer(
            reason="collision_notification",
            extra={"actor_id": actor_id, "actor_type": actor_type,
                   "location": location, "timestamp": timestamp})

    def _record_and_maybe_dump(self, result, ego_speed):
        self.debug_buffer.append(self._debug_frame(result, ego_speed))
        hard_c = result.baseline_metrics.hard_min_clearance
        hard_ttc = result.baseline_metrics.hard_admissible_ttc
        collision_ttc = result.baseline_metrics.hard_collision_ttc
        trigger = bool(
            result.level >= LEVEL_TAKEOVER or
            (np.isfinite(hard_c) and hard_c < self.debug_dump_clearance) or
            (np.isfinite(hard_ttc) and hard_ttc < self.debug_dump_ttc) or
            (np.isfinite(collision_ttc) and collision_ttc < 2.0))
        if trigger:
            self.debug_clear_frames = 0
            if self.debug_auto_dump and not self.debug_event_active:
                self.dump_debug_buffer(reason="automatic_high_risk")
            self.debug_event_active = True
        elif self.debug_event_active:
            self.debug_clear_frames += 1
            if self.debug_clear_frames >= 3:
                self.debug_event_active = False
                self.debug_clear_frames = 0

    def _make_result(self, level, state, mode, reason, selected, baseline,
                     candidates, safe_candidates, shadow_best, ego_speed):
        if (self._follow_candidate is not None and not self._lane_change_execution_active()
                and not self._post_bypass_active and level < LEVEL_TAKEOVER
                and getattr(selected, 'command_speed',0.) < .3):
            selected = self._follow_candidate
            level, state, mode = LEVEL_REPLAN, STATE_REPLAN, 'follow'
            reason = 'fresh_safe_gap_follow_replaces_obsolete_stop'
        stop_requested = mode in ('hold','reserve_stop','controlled_stop','bypass_pause','emergency_brake')
        if stop_requested and not self._lane_change_execution_active() and not self._post_bypass_active:
            blocker = self._confirmed_blocker
            if blocker is not None and (level < LEVEL_TAKEOVER or ego_speed <= self.blocker_stopped_ego_speed):
                alternate, _, _ = self._choose_blocker_candidate(candidates, blocker,
                    self._confirmed_blocker_diag, commit=True, update_confirmation=False)
                if alternate is not None and alternate.path.lane_change and alternate.metrics.admissible_safe:
                    selected = alternate
                    level, state, mode = LEVEL_REPLAN, STATE_REPLAN, 'lane_change'
                    reason = 'fresh_legal_bypass_releases_stationary_hold'
                    self.release_frames, self.release_signature = 0, None
                    self._vru_intervention_actor_id = None
            if self._route_recovery is not None and not selected.path.lane_change:
                selected = self._route_recovery
                level, state, mode = LEVEL_REPLAN, STATE_REPLAN, 'route_recovery'
                reason = 'unsafe_nominal_path_use_connected_route'
        # Every branch, including locked bypass and post-bypass follow, passes
        # through this final arbitration. Historical ownership cannot exempt
        # an unsafe selected trajectory from current physical collision checks.
        selected = self._evaluate_candidate(selected, self._physical_predictions,
                                            self._current_ego_actor)
        if ((selected.moving and not selected.metrics.admissible_safe) or
                (not selected.moving and ego_speed > .3 and
                 not selected.metrics.collision_free and mode != 'emergency_brake')):
            selected = self._emergency_stop_candidate(
                baseline.path.points, self._physical_predictions, self._current_ego_actor)
            level, state, mode = LEVEL_TAKEOVER, STATE_TAKEOVER, 'emergency_brake'
            reason = 'final_trajectory_rejected:' + reason
        if mode in ('bypass_pause', 'hold', 'emergency_brake'):
            if self._paused_since is None:
                self._paused_since = self._motion_timestamp()
        else:
            self._paused_since = None
        result = self._base__make_result(
            level, state, mode, reason, selected, baseline, candidates,
            safe_candidates, shadow_best, ego_speed)
        result.command_speed = float(getattr(selected, 'command_speed', 0.0))
        result.planner_dt = self.planner_dt
        result.physical_execution = True
        result.lateral_authority = ('trustrisk' if selected.path.lane_change or selected.path.name != 'keep' else 'planner')
        result.brake_steer = self._nominal_steer if mode == 'emergency_brake' else None
        result.road_check = getattr(selected, 'road_check', {})
        self._last_final_reason = reason
        self._last_result = result
        return result

    def _emergency_stop_candidate(self, raw_path, predictions, ego_actor=None):
        # Full brake still travels v*latency + v^2/(2a). The old all-zero
        # tensor pretended a moving vehicle could stop instantaneously.
        count = max(2, len(raw_path))
        distance = max(2., self._current_ego_speed * count * self.planner_dt)
        forward = curvature_path(np.linspace(distance/count, distance, count), self._nominal_curvature or 0.)
        path = PathCandidate('keep', forward, reason='physical_current_steering_brake')
        profile = MotionProfile('emergency_stop', 'stop', 0., stop_seconds=2.)
        c = self._combine_path_profile(path, profile)
        self._evaluate_candidate(c, predictions, ego_actor)
        self._candidate_cost(c)
        return c

    def _controlled_stop_candidate(self, raw_path, predictions, ego_actor=None):
        """Build an L2 longitudinal stop that still follows the planner path."""
        path = PathCandidate("keep", raw_path.copy(), side="keep", lane_change=False)
        profile = MotionProfile("controlled_stop", "stop", 0.20,
                                stop_seconds=2.0, comfort_cost=0.5)
        candidate = self._combine_path_profile(path, profile)
        self._evaluate_candidate(candidate, predictions, ego_actor=ego_actor)
        self._candidate_cost(candidate)
        return candidate


    def _lane_generation_gate(self, baseline, blocker, blocker_diag,
                              side_level, side_actor, hold_freshness):
        """Open lateral planning only after a real driving need exists.

        Passive topology observation is always allowed. New lateral trajectory
        generation is not. This makes "L0 safe => no new lane-change control"
        a structural invariant rather than a cost-function preference.
        """
        if self._lane_change_execution_active():
            # Generate both adjacent directions during execution. Selection is
            # still locked to the committed target; the opposite side exists
            # only as a verified FORWARD return-to-source escape path if the
            # target lane suddenly becomes unsafe.
            return True, ("left", "right"), "continue_committed_lane_change"

        hold_valid = bool(hold_freshness.get("valid", False))

        # A moving side-VRU is handled longitudinally by design. Do not dodge
        # laterally unless a separate persistent blocker context exists.
        if (side_level >= LEVEL_REPLAN and side_actor is not None and
                not hold_valid and
                not (blocker is not None and blocker_diag.get("confirmed", False))):
            return False, (), "gate_closed_side_vru_longitudinal_only"

        if hold_valid:
            return True, ("left", "right"), "gate_open_blocked_hold"
        if blocker is not None and blocker_diag.get("confirmed", False):
            return True, ("left", "right"), "gate_open_confirmed_blocker"
        # No generic safety/efficiency lane change.  A transient hazard is
        # handled longitudinally; a normal junction turn remains planner keep.
        return False, (), "gate_closed_blocker_only_policy"

    def step(self, raw_waypoints, predictions, ego_speed, **kwargs):
        self._physical_predictions = list(predictions or [])
        self._raw_for_trace = np.asarray(raw_waypoints).copy()
        # Contract checks reject corrupted inputs before NaNs can imply safety.
        if not np.all(np.isfinite(raw_waypoints)) or not np.isfinite(ego_speed):
            raise ValueError('TrustRisk received non-finite ego/waypoint data')
        for pred in self._physical_predictions:
            points = self._prediction_positions(pred)
            if not len(points) or not np.all(np.isfinite(points)):
                raise ValueError('TrustRisk received invalid prediction')
        self._nominal_steer = float(kwargs.pop('nominal_steer', 0.))
        self._nominal_curvature = kwargs.pop('nominal_curvature', None)
        self._planner_target = kwargs.get('planner_target')
        self._planner_command = kwargs.get('planner_command')
        ego = kwargs.get('ego_actor')
        self._road_validation_context = None
        self._route_reference, self._reference_reason = (None, 'map_not_supplied')
        if ego is not None:
            try:
                self._route_reference, self._reference_reason = connected_reference(
                    self, ego, self._planner_target, max(16., min(28., max(0.,ego_speed)*3.)))
            except Exception as exc:
                self._reference_reason = 'reference_unavailable:'+str(exc)
        self._input_nominal_speed = None
        if self._nominal_curvature is not None:
            points = self._planner_to_trustrisk(raw_waypoints)
            arc = np.linalg.norm(np.diff(np.vstack([np.zeros((1,2)),points]),axis=0),axis=1).sum()
            self._input_nominal_speed = min(self._decision_max_speed, arc/(len(points)*self.planner_dt))
            horizon = max(4., max(ego_speed,self._input_nominal_speed)*len(points)*self.planner_dt+1.)
            nominal = curvature_path(np.linspace(horizon/len(points),horizon,len(points)), self._nominal_curvature)
            raw_waypoints = self._trustrisk_to_planner(nominal)
        return self._base_step(
            raw_waypoints, self._physical_predictions, ego_speed, **kwargs)

    def _base___init__(self, config=None):
        self.config = dict(config or {})
        def cfg(name, default, cast=float):
            env_name = "TRUSTRISK_" + name.upper()
            return cast(os.environ.get(env_name, self.config.get(name, default)))

        self.decision_dt = cfg("decision_dt", 0.5)
        self.planner_dt = cfg("planner_dt", 0.2)
        self.prediction_dt = cfg("prediction_dt", 0.5)
        self.prediction_start_at_zero = bool(cfg("prediction_start_at_zero", 1, int))
        self.coord_order = str(os.environ.get(
            "TRUSTRISK_COORD_ORDER", self.config.get("coord_order", "right_forward"))).lower()
        self.runtime_mode = str(os.environ.get(
            "TRUSTRISK_MODE", self.config.get("mode", "oracle"))).lower()
        # V2Xverse planner native frame is [right, -forward]. TrustRisk uses
        # one explicit internal frame [right, +forward] for all geometry.
        self.planner_coord_order = str(os.environ.get(
            "TRUSTRISK_PLANNER_COORD_ORDER",
            self.config.get("planner_coord_order", "right_negative_forward"),
        )).lower()
        if self.planner_coord_order not in (
                "right_negative_forward", "right_forward"):
            raise ValueError(
                "TRUSTRISK_PLANNER_COORD_ORDER must be "
                "right_negative_forward or right_forward")
        self.oracle_use_carla_kinematics = bool(
            cfg("oracle_use_carla_kinematics", 1, int))

        # TRUSTRISK_CARLA_VERTICAL_VALIDITY_V1
        # CARLA ScenarioRunner may pre-spawn future actors underground (for
        # example DynamicObjectCrossing moves its walker hundreds of metres
        # below the road until activation).  Such actors still exist in
        # world.get_actor(), so a 2-D x/y-only Oracle would otherwise create a
        # phantom obstacle.  These are validity limits, not driving-policy
        # tuning knobs, and are intentionally kept internal rather than adding
        # more runtime parameters to the already compact policy surface.
        self.carla_actor_max_road_z_error = 3.0
        self.carla_actor_max_ego_z_gap = 8.0

        self.ego_radius = cfg("ego_radius", 1.0)
        self.vehicle_radius = cfg("vehicle_radius", 1.2)
        self.pedestrian_radius = cfg("pedestrian_radius", 0.45)
        self.bicycle_radius = cfg("bicycle_radius", 0.75)
        self.unknown_radius = cfg("unknown_radius", 0.8)
        self.uncertainty_inflation = cfg("uncertainty_inflation", 0.25)

        self.safe_clearance = cfg("safe_clearance", 1.0)
        self.safe_ttc = cfg("safe_ttc", 1.5)
        self.safe_risk = cfg("safe_risk", 0.75)

        # Three-tier safety semantics. ``hard_safe`` remains a compatibility
        # alias for admissible_safe; it no longer means merely non-overlap.
        self.admissible_clearance = cfg("admissible_clearance", 0.5)
        self.admissible_ttc = cfg("admissible_ttc", 0.5)
        self.admissible_risk = cfg("admissible_risk", 1.0)
        self.l1_min_clearance = cfg("l1_min_clearance", 1.5)
        self.l1_min_ttc = cfg("l1_min_ttc", 2.0)
        self.l1_max_risk = cfg("l1_max_risk", 0.55)
        self.collision_clearance = cfg("collision_clearance", 0.0)
        self.conflict_clearance = cfg("conflict_clearance", 1.5)
        self.warning_clearance = cfg("warning_clearance", 4.0)
        self.warning_risk = cfg("warning_risk", 0.08)
        # Explicit state semantics. L0 is stricter than L1; L2 requires an
        # admissible alternative; L3 is mandatory when no admissible action
        # exists or an immediate hazard is detected.
        self.l0_min_clearance = cfg("l0_min_clearance", self.warning_clearance)
        self.l0_min_ttc = cfg("l0_min_ttc", 4.0)
        self.l0_max_risk = cfg("l0_max_risk", self.warning_risk)
        self.risk_sigma = cfg("risk_sigma", 1.5)
        self.time_decay = cfg("time_decay", 0.12)
        self.warning_horizon_s = cfg("warning_horizon_s", 7.0)

        self.path_corridor_half_width = cfg("path_corridor_half_width", 1.25)
        self.rear_ignore_forward = cfg("rear_ignore_forward", -2.0)
        self.closing_delta = cfg("closing_delta", 0.15)
        self.lane_change_rear_clearance = cfg("lane_change_rear_clearance", 1.5)
        self.lane_change_rear_ttc = cfg("lane_change_rear_ttc", 3.0)
        self.rear_emergency_ttc = cfg("rear_emergency_ttc", 1.0)
        self.rear_soft_weight = cfg("rear_soft_weight", 0.35)
        self.rear_same_lane_half_width = cfg("rear_same_lane_half_width", 1.75)

        # Speed-dependent immediate VRU protection.
        self.response_latency = cfg("response_latency", 0.2)
        self.emergency_deceleration = cfg("emergency_deceleration", 5.0)
        self.vru_stop_buffer = cfg("vru_stop_buffer", 0.8)
        self.vru_immediate_ttc = cfg("vru_immediate_ttc", 0.5)
        self.vru_immediate_clearance = cfg("vru_immediate_clearance", 0.5)
        self.vru_immediate_lateral = cfg("vru_immediate_lateral", 2.0)
        self.general_immediate_ttc = cfg("general_immediate_ttc", 0.5)
        self.general_current_clearance = cfg("general_current_clearance", 0.8)
        self.general_immediate_lateral = cfg("general_immediate_lateral", 1.2)

        # Ghost-pedestrian / side-front VRU protection. These settings create
        # a real L1-L2-L3 intervention band before the VRU enters the narrow
        # path corridor.
        self.vru_swept_half_width = cfg("vru_swept_half_width", 1.8)
        self.vru_side_monitor_width = cfg("vru_side_monitor_width", 4.5)
        self.vru_side_monitor_forward = cfg("vru_side_monitor_forward", 12.0)
        self.vru_toward_speed_min = cfg("vru_toward_speed_min", 0.25)
        self.vru_l1_tte = cfg("vru_l1_tte", 4.0)
        self.vru_l2_tte = cfg("vru_l2_tte", 2.5)
        self.vru_collision_ttc_threshold = cfg(
            "vru_collision_ttc_threshold", 0.5)
        self.vru_emergency_margin = cfg("vru_emergency_margin", 0.30)
        self.vru_emergency_current_clearance = cfg(
            "vru_emergency_current_clearance", 0.25)
        self.comfortable_deceleration = cfg(
            "comfortable_deceleration", 2.5)
        self.l2_max_deceleration = cfg("l2_max_deceleration", 3.5)
        self.l2_reserve_buffer = cfg("l2_reserve_buffer", 0.8)
        self.l2_worsening_frames = cfg("l2_worsening_frames", 2, int)

        # Persistent-blocker / blocker-bypass logic. Detection range is not a
        # lane-change trigger: lateral authority still requires confirmation.
        # While confirmation is accumulating, the reserve-space guard may only
        # slow/stop longitudinally so that a later bypass remains geometrically
        # possible.
        self.desired_speed = cfg("desired_speed", 6.0)
        self.blocker_confirm_time = cfg("blocker_confirm_time", 0.8)
        self.blocker_forward_range = cfg("blocker_forward_range", 15.0)
        self.blocker_stationary_speed = cfg("blocker_stationary_speed", 0.45)
        self.blocker_slow_speed_deficit = cfg("blocker_slow_speed_deficit", 2.0)
        self.blocker_crossing_lateral_speed = cfg("blocker_crossing_lateral_speed", 0.25)
        self.blocker_clear_time_threshold = cfg("blocker_clear_time_threshold", 2.0)
        self.blocker_lane_confirm_frames = cfg("blocker_lane_confirm_frames", 2, int)
        self.blocker_bypass_vru_clearance = cfg("blocker_bypass_vru_clearance", 1.5)
        self.blocker_stopped_ego_speed = cfg("blocker_stopped_ego_speed", 0.15)
        self.blocker_path_extension = cfg("blocker_path_extension", 30.0)
        # Historical hold ownership is deliberately released on the first
        # cycle in which the held actor is no longer a real keep-path blocker.
        # CARLA truth is available here, so stale hold hysteresis adds more
        # false stopping than useful robustness.
        self.blocker_hold_clear_frames = 1
        self.blocker_hold_min_forward = cfg(
            "blocker_hold_min_forward", 0.30)
        # Occupancy is deliberately narrower than collision relevance.  A
        # roadside actor must not become a persistent blocker merely because
        # the ego safety envelope is wide.
        self.blocker_occupancy_half_width = cfg("blocker_occupancy_half_width", 1.20)
        self.blocker_occupancy_margin = cfg("blocker_occupancy_margin", 0.20)

        # A legal adjacent-lane path must complete its lateral transition over
        # a finite distance.  V5.5 blended over the entire planner horizon,
        # which could leave the vehicle in the blocked lane at the obstacle.
        self.lane_change_completion_distance = cfg("lane_change_completion_distance", 8.0)
        self.lane_change_min_completion_distance = cfg("lane_change_min_completion_distance", 4.0)

        # Junction / intersection lane-generation fallback. CARLA connector
        # waypoints often do not expose get_left_lane()/get_right_lane() even
        # when a parallel drivable lane physically exists. The fallback never
        # declares a path safe by itself: it only generates a geometric
        # candidate, then the normal actor/rear/VRU safety checks still decide
        # whether that candidate is admissible.
        self.junction_fallback_enabled = bool(
            cfg("junction_fallback_enabled", 1, int))
        self.junction_fallback_scan_distance = cfg(
            "junction_fallback_scan_distance", 12.0)
        self.junction_fallback_default_lane_width = cfg(
            "junction_fallback_default_lane_width", 3.5)
        self.junction_fallback_min_lane_width = cfg(
            "junction_fallback_min_lane_width", 2.7)
        self.junction_fallback_max_lane_width = cfg(
            "junction_fallback_max_lane_width", 4.2)
        self.topology_target_direction_dot = cfg(
            "topology_target_direction_dot", 0.60)
        self.single_bypass_per_blocker = bool(
            cfg("single_bypass_per_blocker", 1, int))
        # Passive pre-junction topology memory. This observer is deliberately
        # control-free: it records legal adjacent lanes while the ego is still
        # on an ordinary road, but it cannot change level/trajectory/control.
        self.topology_snapshot_max_distance = cfg(
            "topology_snapshot_max_distance", 40.0)
        self.weight_risk = cfg("weight_risk", 8.0)
        self.weight_efficiency = cfg("weight_efficiency", 4.0)
        self.weight_comfort = cfg("weight_comfort", 0.8)
        self.weight_stop = cfg("weight_stop", 2.5)
        self.weight_lane_change = cfg("weight_lane_change", 1.0)
        self.weight_route = cfg("weight_route", 2.0)
        self.weight_rear_soft = cfg("weight_rear_soft", 0.5)

        self.lane_change_cooldown_frames = cfg("lane_change_cooldown_frames", 20, int)
        self.route_feasible_max_endpoint_error = cfg(
            "route_feasible_max_endpoint_error", 10.0)
        self.release_confirm_frames = cfg("release_confirm_frames", 3, int)

        # Ring-buffer diagnostics. High-risk and L3 events are dumped
        # automatically; notify_collision() can be called by an external
        # collision callback to dump the same pre-event history.
        self.debug_ring_size = cfg("debug_ring_size", 30, int)
        self.debug_auto_dump = bool(cfg("debug_auto_dump", 1, int))
        self.debug_dump_clearance = cfg("debug_dump_clearance", 1.0)
        self.debug_dump_ttc = cfg("debug_dump_ttc", 1.0)
        self.debug_log_dir = Path(str(os.environ.get(
            "TRUSTRISK_DEBUG_LOG_DIR",
            self.config.get("debug_log_dir", "/tmp/trustrisk_debug"))))
        self.debug_buffer = deque(maxlen=max(5, self.debug_ring_size))
        self.debug_event_active = False
        self.debug_clear_frames = 0
        self.debug_last_dump_path = None
        self._current_timestamp = None
        self._current_ego_actor = None
        self._current_ego_speed = 0.0
        self._carla_state_cache = {}
        self._motion_state_cache = {}
        self._blocker_path_topology_cache = {}
        self._actor_motion_history = {}
        self._synthetic_time = 0.0
        self._current_frame_time = 0.0
        self._l2_hazard_actor_id = None
        self._l2_hazard_forward = float("inf")
        self._l2_hazard_tte = float("inf")
        self._l2_hazard_collision_ttc = float("inf")
        self._l2_worsening_count = 0
        # Side-VRU intervention continuity.  Once the same pedestrian/bicycle
        # has genuinely required L2/L3 intervention, a one-frame change in
        # lateral-velocity sign (for example after crossing the lane centre)
        # must not demote the controller back to L1 while the actor is still
        # in/near the ego swept corridor.  The latch is identity memory only;
        # it releases after the actor has physically cleared the corridor for
        # the normal release-confirmation window.
        self._vru_intervention_actor_id = None
        self._vru_intervention_clear_frames = 0
        self._vru_intervention_last_actor = ActorRisk()
        self._lane_generation_diag = {}
        self._last_lane_diag = {}
        self._blocker_tracks = {}
        self._blocker_pending_lane_side = None
        self._blocker_pending_lane_frames = 0
        self._blocker_pending_actor_id = None
        self._blocked_hold_actor_id = None
        self._blocked_hold_clear_frames = 0
        self._blocked_hold_status = "none"
        self._blocked_hold_last_actor = ActorRisk()
        self._last_blocker_diag = {}
        self._lane_topology_snapshot = None
        self._lane_topology_diag = {
            "status": "none", "left": "unknown", "right": "unknown"}
        self._lane_candidate_gate = "not_evaluated"

        self.state = STATE_NORMAL
        self.level = LEVEL_NORMAL
        self.release_frames = 0
        self.release_signature = None
        self.lane_change_target_lane_id = None
        self.lane_change_target_lane_key = None
        self.lane_change_target_forward_keys = set()
        # Keep the last physical waypoint on the committed target topology.
        # CARLA may change road/section/lane identifiers on a connector while
        # the lateral manoeuvre is still executing.  A live waypoint lets us
        # advance along the already-selected topology instead of interpreting
        # that identifier change as loss of the target lane.
        self._lane_change_last_target_anchor_wp = None
        self.lane_change_source_lane_id = None
        self.lane_change_source_lane_key = None
        self.lane_change_completion_pending = False
        self.lane_change_lock_remaining = 0
        self.lane_change_cooldown_remaining = 0
        self._lane_change_returning_to_source = False
        # The blocker bypass has three distinct phases:
        #   executing -> completed, or executing -> forward return to source.
        # "Committed" below now means physically COMPLETED, not merely that a
        # lane-change command was emitted. This prevents an interrupted first
        # command from suppressing the retry/continuation needed to finish it.
        self._bypass_executing_actor_id = None
        self._bypass_executing_side = None
        self._bypass_committed_actor_id = None
        self._bypass_committed_side = None
        self._bypass_committed_target_key = None
        self._bypass_committed_target_lane_id = None
        # Post-bypass ownership bridges the gap between physically reaching
        # the temporary bypass lane and safely handing control back to the
        # native planner.  The planner may still publish waypoints on the old
        # lane for several cycles, especially around a junction.  Do not let
        # that lag pull the ego back toward the blocker.
        self._post_bypass_active = False
        self._post_bypass_actor_id = None
        self._post_bypass_side = None
        self._post_bypass_lane_key = None
        self._post_bypass_lane_id = None
        self._post_bypass_source_lane_key = None
        self._post_bypass_source_lane_id = None
        self._post_bypass_target_forward_keys = set()
        self._bypass_source_forward_keys = set()
        self._post_bypass_source_forward_keys = set()
        # Planner handoff is allowed only after the ORIGINAL bypass blocker is
        # physically behind the ego for consecutive observations.  A single
        # CARLA get_actor() dropout must never be interpreted as "passed".
        self._post_bypass_pass_clear_frames = 0
        self._post_bypass_missing_frames = 0
        self._post_bypass_last_forward = float("inf")
        # A route-resync event is explicit evidence that RoutePlanner removed
        # only stale LANEFOLLOW nodes behind the ego.  Latch that evidence
        # across the short stability window used for guarded planner handoff.
        self._post_bypass_route_resynced = False
        self._post_bypass_forward_handoff_frames = 0
        self.tracker = MetricTracker(self.decision_dt)
        self._validate_semantic_thresholds()

    def _base__carla_current_state(self, prediction, ego_actor):
        if ego_actor is None:
            return None
        actor_id = self._prediction_actor_id(prediction)
        if actor_id is None:
            return None
        if actor_id in self._carla_state_cache:
            return self._carla_state_cache[actor_id]
        try:
            world = ego_actor.get_world()
            actor = world.get_actor(int(actor_id))
            if actor is None:
                return None
            location = actor.get_location()
            transform = ego_actor.get_transform()

            # Validate the CARLA actor in 3-D *before* converting it to the
            # TrustRisk 2-D road frame.  If CARLA has pre-spawned the actor
            # underground, do not fall back to the predictor for the same ID:
            # that would merely resurrect the same phantom actor in 2-D.
            ego_z = float(getattr(getattr(transform, "location", None),
                                  "z", float("nan")))
            actor_z = float(location.z)
            ego_z_gap = (abs(actor_z - ego_z) if np.isfinite(ego_z)
                         else float("nan"))
            road_z_error = float("nan")
            road_wp = None
            try:
                carla_map = world.get_map()
                road_wp = carla_map.get_waypoint(
                    location, project_to_road=True)
                if road_wp is not None:
                    road_z = float(road_wp.transform.location.z)
                    road_z_error = abs(actor_z - road_z)
            except Exception:
                road_z_error = float("nan")

            alive = True
            try:
                alive = bool(actor.is_alive)
            except Exception:
                alive = True

            invalid_reason = ""
            if not alive:
                invalid_reason = "carla_actor_not_alive"
            elif (np.isfinite(road_z_error) and
                  road_z_error > self.carla_actor_max_road_z_error):
                invalid_reason = "carla_actor_off_road_vertical"
            elif (np.isfinite(ego_z_gap) and
                  ego_z_gap > self.carla_actor_max_ego_z_gap):
                invalid_reason = "carla_actor_different_vertical_level"

            if invalid_reason:
                state = {
                    "valid": False,
                    "invalid_reason": invalid_reason,
                    "local": np.asarray([float("nan"), float("nan")],
                                        dtype=np.float32),
                    "type_id": str(getattr(actor, "type_id", "")),
                    "world_xyz": (float(location.x), float(location.y), actor_z),
                    "road_z_error": road_z_error,
                    "ego_z_gap": ego_z_gap,
                    "physical_radius": float("nan"),
                    "occupancy_lateral_radius": float("nan"),
                    "lane_key": None,
                    "lane_width": float("nan"),
                    "lane_center_offset": float("nan"),
                    "lane_lateral_half_extent": float("nan"),
                    "lane_fully_contained": False,
                    "lane_is_junction": False,
                    "actor_speed": float("nan"),
                    "true_lateral_velocity": float("nan"),
                    "true_forward_velocity": float("nan"),
                }
                self._carla_state_cache[actor_id] = state
                return state

            local = self._world_to_local(
                np.asarray([[location.x, location.y]], dtype=np.float32),
                transform)[0]
            physical_radius = float("nan")
            occupancy_lateral_radius = float("nan")
            lane_lateral_half_extent = float("nan")
            bounding_box = getattr(actor, "bounding_box", None)
            extent = getattr(bounding_box, "extent", None)
            if extent is not None:
                try:
                    physical_radius = max(
                        0.1,
                        math.hypot(float(extent.x), float(extent.y)))
                except Exception:
                    physical_radius = float("nan")
                # Blocker occupancy is a lateral-overlap question.  Using the
                # bounding-box diagonal here (the collision radius above)
                # makes a long van in the adjacent lane look as wide as it is
                # long.  Project the oriented box onto the ego lateral axis
                # instead; keep the diagonal only for collision clearance.
                try:
                    actor_transform = actor.get_transform()
                    actor_forward = actor_transform.get_forward_vector()
                    actor_right = actor_transform.get_right_vector()
                    ego_right = transform.get_right_vector()
                    occupancy_lateral_radius = (
                        abs(float(actor_forward.x) * float(ego_right.x) +
                            float(actor_forward.y) * float(ego_right.y)) *
                        abs(float(extent.x)) +
                        abs(float(actor_right.x) * float(ego_right.x) +
                            float(actor_right.y) * float(ego_right.y)) *
                        abs(float(extent.y)))
                    occupancy_lateral_radius = max(
                        0.1, float(occupancy_lateral_radius))
                except Exception:
                    occupancy_lateral_radius = float("nan")

            lane_key = None
            lane_width = float("nan")
            lane_center_offset = float("nan")
            lane_fully_contained = False
            lane_is_junction = False
            if road_wp is not None:
                lane_key = self._lane_key(road_wp)
                lane_is_junction = self._waypoint_is_junction(road_wp)
                try:
                    lane_width = float(getattr(road_wp, "lane_width"))
                    lane_center = road_wp.transform.location
                    lane_right = road_wp.transform.get_right_vector()
                    lane_center_offset = (
                        (float(location.x) - float(lane_center.x)) *
                        float(lane_right.x) +
                        (float(location.y) - float(lane_center.y)) *
                        float(lane_right.y))
                    if extent is not None:
                        actor_transform = actor.get_transform()
                        actor_forward = actor_transform.get_forward_vector()
                        actor_right = actor_transform.get_right_vector()
                        lane_lateral_half_extent = (
                            abs(float(actor_forward.x) * float(lane_right.x) +
                                float(actor_forward.y) * float(lane_right.y)) *
                            abs(float(extent.x)) +
                            abs(float(actor_right.x) * float(lane_right.x) +
                                float(actor_right.y) * float(lane_right.y)) *
                            abs(float(extent.y)))
                        lane_fully_contained = bool(
                            np.isfinite(lane_width) and lane_width > 0.1 and
                            abs(lane_center_offset) + lane_lateral_half_extent <=
                            0.5 * lane_width + 0.05)
                except Exception:
                    lane_width = float("nan")
                    lane_center_offset = float("nan")
                    lane_lateral_half_extent = float("nan")
                    lane_fully_contained = False
            actor_speed = float("nan")
            true_lateral_velocity = float("nan")
            true_forward_velocity = float("nan")
            try:
                velocity = actor.get_velocity()
                vx, vy, vz = float(velocity.x), float(velocity.y), float(velocity.z)
                actor_speed = math.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
                ego_forward = transform.get_forward_vector()
                try:
                    ego_right = transform.get_right_vector()
                    rx, ry = float(ego_right.x), float(ego_right.y)
                except AttributeError:
                    rx, ry = -float(ego_forward.y), float(ego_forward.x)
                true_lateral_velocity = vx * rx + vy * ry
                true_forward_velocity = (
                    vx * float(ego_forward.x) + vy * float(ego_forward.y))
            except Exception:
                actor_speed = float("nan")
            state = {
                "valid": True,
                "invalid_reason": "",
                "local": local,
                "type_id": str(getattr(actor, "type_id", "")),
                "world_xyz": (float(location.x), float(location.y), float(location.z)),
                "road_z_error": road_z_error,
                "ego_z_gap": ego_z_gap,
                "physical_radius": physical_radius,
                "occupancy_lateral_radius": occupancy_lateral_radius,
                "lane_key": lane_key,
                "lane_width": lane_width,
                "lane_center_offset": lane_center_offset,
                "lane_lateral_half_extent": lane_lateral_half_extent,
                "lane_fully_contained": lane_fully_contained,
                "lane_is_junction": lane_is_junction,
                "actor_speed": actor_speed,
                "true_lateral_velocity": true_lateral_velocity,
                "true_forward_velocity": true_forward_velocity,
            }
            self._carla_state_cache[actor_id] = state
            return state
        except Exception:
            self._carla_state_cache[actor_id] = None
            return None

    def _base__carla_actor_local_by_id(self, actor_id, ego_actor):
        """Return a current 3-D-valid CARLA actor position in ego road frame."""
        if actor_id is None or ego_actor is None:
            return None, "actor_or_ego_missing"
        try:
            world = ego_actor.get_world()
            actor = world.get_actor(int(actor_id))
            if actor is None:
                return None, "actor_missing"
            try:
                if not bool(actor.is_alive):
                    return None, "actor_not_alive"
            except Exception:
                pass
            location = actor.get_location()
            transform = ego_actor.get_transform()
            ego_z = float(transform.location.z)
            actor_z = float(location.z)
            if abs(actor_z - ego_z) > self.carla_actor_max_ego_z_gap:
                return None, "actor_vertical_invalid"
            try:
                road_wp = world.get_map().get_waypoint(
                    location, project_to_road=True)
                if road_wp is not None:
                    road_z = float(road_wp.transform.location.z)
                    if abs(actor_z - road_z) > self.carla_actor_max_road_z_error:
                        return None, "actor_off_road_vertical"
            except Exception:
                pass
            local = self._world_to_local(
                np.asarray([[location.x, location.y]], dtype=np.float32),
                transform)[0]
            return local, "ok"
        except Exception as exc:
            return None, "actor_query_failed:{}".format(exc)

    def _base__actor_type(self, prediction):
        value = self._actor_attr(
            prediction,
            ("object_type", "class_name", "category", "label", "actor_type"),
            "unknown",
        )
        text = str(value).lower()
        if "ped" in text or "walker" in text or text == "person" or text == "1":
            return "pedestrian"
        if "bicy" in text or "cycl" in text or text in ("2", "3"):
            return "bicycle"
        if "veh" in text or "car" in text or "truck" in text or text == "0":
            return "vehicle"
        return "unknown"

    def _base__actor_motion_state(self, actor_id, actor_type, current_position,
                            actor_path, measured_lateral_velocity=float("nan"),
                            measured_forward_velocity=float("nan"),
                            measured_speed=float("nan"), trusted_motion=False):
        key = actor_id if actor_id is not None else (
            actor_type, round(float(current_position[0]), 2),
            round(float(current_position[1]), 2))
        if key in self._motion_state_cache:
            return self._motion_state_cache[key]

        now = self._motion_timestamp()
        history = self._actor_motion_history.setdefault(key, deque(maxlen=4))

        # Relative ego-frame history is valid only as fallback.  When CARLA
        # supplies the actor's true world velocity, using ego-relative position
        # change would misclassify a stationary roadside actor as moving toward
        # the lane simply because the ego vehicle moved.
        if trusted_motion and np.isfinite(measured_lateral_velocity):
            lateral_velocity = float(measured_lateral_velocity)
        else:
            lateral_velocity = 0.0
            if history:
                previous_time, previous_right, _ = history[-1]
                dt = now - previous_time
                if dt > 1e-4:
                    lateral_velocity = (
                        float(current_position[0]) - previous_right) / dt
            elif actor_path.shape[0] >= 2:
                dt = max(float(self.prediction_dt), 1e-3)
                lateral_velocity = float(actor_path[1, 0] - actor_path[0, 0]) / dt

        if trusted_motion and np.isfinite(measured_forward_velocity):
            forward_velocity = float(measured_forward_velocity)
        else:
            forward_velocity = 0.0
            if history:
                previous_time, _, previous_forward = history[-1]
                dt = now - previous_time
                if dt > 1e-4:
                    forward_velocity = (
                        float(current_position[1]) - previous_forward) / dt
            elif actor_path.shape[0] >= 2:
                dt = max(float(self.prediction_dt), 1e-3)
                forward_velocity = float(actor_path[1, 1] - actor_path[0, 1]) / dt

        if (not history or abs(now - history[-1][0]) > 1e-5):
            history.append((now, float(current_position[0]),
                            float(current_position[1])))

        current_abs_right = abs(float(current_position[0]))
        swept_lateral_distance = max(
            0.0, current_abs_right - self.vru_swept_half_width)
        inward_velocity = bool(
            float(current_position[0]) * lateral_velocity < 0.0 and
            abs(lateral_velocity) >= self.vru_toward_speed_min)

        predicted_enters_swept = False
        predicted_tte = float("inf")
        for index, point in enumerate(actor_path):
            if (abs(float(point[0])) <= self.vru_swept_half_width and
                    -0.5 <= float(point[1]) <= self.vru_side_monitor_forward):
                predicted_enters_swept = True
                step = float(index) if self.prediction_start_at_zero else float(index + 1)
                predicted_tte = step * float(self.prediction_dt)
                break

        analytic_tte = float("inf")
        if inward_velocity and swept_lateral_distance > 0.0:
            analytic_tte = swept_lateral_distance / max(
                abs(lateral_velocity), 1e-3)
        elif current_abs_right <= self.vru_swept_half_width:
            analytic_tte = 0.0

        predicted_inward = bool(
            actor_path.shape[0] >= 2 and
            abs(float(actor_path[-1, 0])) + 0.15 < current_abs_right)

        if trusted_motion:
            # In Oracle/CARLA mode true actor velocity is the authority for
            # *motion intent*. Prediction geometry remains available for risk
            # evaluation, but it cannot create a ghost TTE for a stationary
            # actor. This fixes the V5.5 speed=0/vlat=0/TTE<1 contradiction.
            moving_toward = inward_velocity
            time_to_enter = analytic_tte
            predicted_entry_from_side = False
        else:
            moving_toward = bool(
                inward_velocity or
                (predicted_enters_swept and predicted_inward))
            time_to_enter = min(predicted_tte, analytic_tte)
            predicted_entry_from_side = bool(
                predicted_enters_swept and
                (current_abs_right > self.vru_swept_half_width or predicted_inward))

        side_vru_watch = bool(
            actor_type in ("pedestrian", "bicycle") and
            -0.5 <= float(current_position[1]) <= self.vru_side_monitor_forward and
            current_abs_right <= self.vru_side_monitor_width and
            (moving_toward or predicted_entry_from_side))

        state = {
            "lateral_velocity": lateral_velocity,
            "forward_velocity": forward_velocity,
            "time_to_enter": time_to_enter,
            "moving_toward_corridor": moving_toward,
            "predicted_enters_swept": predicted_enters_swept,
            "side_vru_watch": side_vru_watch,
            "swept_lateral_distance": swept_lateral_distance,
            "trusted_motion": bool(trusted_motion),
        }
        self._motion_state_cache[key] = state
        return state

    def _extent(self, prediction):
        meta = getattr(prediction, 'metadata', {}) or {}
        kind = self._actor_type(prediction)
        defaults = {'vehicle': (2.4, 1.0), 'bicycle': (1.0, 0.4),
                    'pedestrian': (0.4, 0.4)}
        length, width = defaults.get(kind, (1.2, 1.2))
        length = float(meta.get('half_length', length))
        width = float(meta.get('half_width', width))
        if not np.isfinite(length + width) or min(length, width) <= 0:
            raise ValueError('invalid obstacle dimensions')
        yaw = float(meta.get('yaw_local', 0.0))
        if not np.isfinite(yaw):
            raise ValueError('invalid obstacle heading')
        return (length, width), yaw

    def _ego_extent(self):
        try:
            box = self._current_ego_actor.bounding_box
            # Include reference-point offset, including the front bumper.
            return (float(box.extent.x) + abs(float(box.location.x)),
                    float(box.extent.y) + abs(float(box.location.y)))
        except Exception:
            return (2.45, 1.0)

    def _physical_clearances(self, candidate, prediction, current):
        future = self._prediction_positions(prediction)
        extent, actor_yaw = self._extent(prediction)
        horizon = min(len(future) * self.prediction_dt,
                      len(candidate.waypoints) * self.planner_dt)
        times = np.linspace(0.0, horizon, max(2, int(math.ceil(horizon / .05)) + 1))
        knots = np.arange(len(future) + 1) * self.prediction_dt
        actor_nodes = np.vstack([current, future])
        actor_xy = np.stack([np.interp(times, knots, actor_nodes[:, i])
                             for i in (0, 1)], axis=-1)
        ego_xy = sample_path(candidate.waypoints, self.planner_dt, times)
        headings = np.r_[0.0, path_yaws(candidate.waypoints)]
        ego_yaw = np.interp(times, np.arange(len(headings)) * self.planner_dt, headings)
        ego_extent = self._ego_extent()
        # The submitted logs contain acceleration up to 7.62 m/s^2 and
        # braking up to 12.54 m/s^2; a single 1.5 m/s^2 rollout was inadequate.
        # Enclose slower/faster execution at each time, rather than pretending
        # that a PID throttle exactly realizes the nominal acceleration.
        if hasattr(candidate, 'execution_bounds'):
            low, high = [sample_path(p,self.planner_dt,times) for p in candidate.execution_bounds]
            separation = high-low
            ef = np.stack([np.sin(ego_yaw),np.cos(ego_yaw)],-1)
            er = np.stack([np.cos(ego_yaw),-np.sin(ego_yaw)],-1)
            ego_xy = .5*(low+high)
            yaw_pad = np.zeros(len(times))
            for bound in candidate.execution_bounds:
                headings_b = np.r_[0.,path_yaws(bound)]
                yaw_b = np.interp(times,np.arange(len(headings_b))*self.planner_dt,headings_b)
                yaw_pad=np.maximum(yaw_pad,np.abs(yaw_b-ego_yaw)*np.linalg.norm(ego_extent))
            ego_extent=(ego_extent[0]+.5*np.abs(np.sum(separation*ef,axis=1))+yaw_pad,
                        ego_extent[1]+.5*np.abs(np.sum(separation*er,axis=1))+yaw_pad)
        gaps = box_gap(actor_xy - ego_xy, ego_yaw, actor_yaw,
                       ego_extent, extent)
        # Conservative motion envelope between samples: includes relative
        # translation and rotation of the ego footprint. It catches a fast
        # crossing actor between two apparently collision-free endpoints.
        rel_step = np.linalg.norm(np.diff(actor_xy - ego_xy, axis=0), axis=1)
        turn_step = np.abs(np.diff(ego_yaw)) * np.linalg.norm(self._ego_extent())
        envelope = .5 * (rel_step + turn_step)
        pads = np.maximum(np.r_[0., envelope], np.r_[envelope, 0.])
        inflation = self.uncertainty_inflation * self._prediction_uncertainty(prediction)
        return times, gaps - pads - inflation, extent, actor_yaw

    def _base__risk_against_actor(self, candidate, prediction, ego_actor=None):
        actor_path = self._prediction_positions(prediction)
        if actor_path.shape[0] == 0:
            return None

        # A CARLA actor that exists but is vertically invalid is intentionally
        # ignored for this cycle.  Crucially, do not let _current_position()
        # fall back to its prediction tensor for that same actor ID.
        carla_state = self._carla_current_state(prediction, ego_actor)
        if (carla_state is not None and
                not bool(carla_state.get("valid", True))):
            return None
        steps = min(
            actor_path.shape[0],
            max(1, int(math.ceil(self.warning_horizon_s /
                                 max(self.prediction_dt, 1e-3)))))
        actor_path = actor_path[:steps]
        candidate_path = self._candidate_at_prediction_times(
            candidate.waypoints, steps)
        current_position, current_diag = self._current_position(
            prediction, actor_path, ego_actor=ego_actor)
        if (current_diag["source"] == "carla_actor" and
                actor_path.shape[0] > 0):
            actor_path = actor_path + (
                current_position - current_diag["prediction_first"])[None, :]

        actor_type = self._actor_type(prediction)
        carla_type = current_diag["carla_type_id"].lower()
        if "walker" in carla_type or "pedestrian" in carla_type:
            actor_type = "pedestrian"
        elif "bicycle" in carla_type or "bike" in carla_type:
            actor_type = "bicycle"
        elif "vehicle" in carla_type:
            actor_type = "vehicle"
        actor_id = self._prediction_actor_id(prediction)

        carla_radius = current_diag.get("physical_radius", float("nan"))
        actor_radius = (
            float(carla_radius) if np.isfinite(carla_radius)
            else self._actor_radius(prediction, actor_type=actor_type))
        uncertainty_margin = (
            self.uncertainty_inflation *
            self._prediction_uncertainty(prediction))
        combined_radius = self.ego_radius + actor_radius + uncertainty_margin
        path_relevance_radius = combined_radius
        path_relevance_reason = "legacy_combined_radius"
        if actor_type == "vehicle":
            (path_relevance_radius,
             path_relevance_reason) = self._vehicle_path_relevance_radius(
                current_diag, actor_radius, uncertainty_margin)
        enters_corridor, rear_only, region = self._actor_relevance(
            actor_path, candidate_path, path_relevance_radius,
            current_position)

        true_lateral_velocity = current_diag.get(
            "true_lateral_velocity", float("nan"))
        true_forward_velocity = current_diag.get(
            "true_forward_velocity", float("nan"))
        actor_speed = current_diag.get("actor_speed", float("nan"))
        trusted_motion = bool(
            current_diag.get("source") == "carla_actor" and
            np.isfinite(true_lateral_velocity) and
            np.isfinite(true_forward_velocity))

        # For the Oracle MVP, current CARLA ground-truth kinematics are the
        # authoritative actor trajectory source.  This prevents a stale or
        # ego-relative prediction tensor from making a stationary roadside
        # actor sweep through the lane simply because ego moved.  Learned/
        # prediction modes keep their supplied future trajectories unchanged.
        if (trusted_motion and self.runtime_mode == "oracle" and
                self.oracle_use_carla_kinematics):
            if self.prediction_start_at_zero:
                future_times = (np.arange(actor_path.shape[0], dtype=np.float32) *
                                float(self.prediction_dt))
            else:
                future_times = (np.arange(1, actor_path.shape[0] + 1, dtype=np.float32) *
                                float(self.prediction_dt))
            velocity_local = np.asarray(
                [true_lateral_velocity, true_forward_velocity], dtype=np.float32)
            actor_path = (current_position[None, :] +
                          future_times[:, None] * velocity_local[None, :])
            enters_corridor, rear_only, region = self._actor_relevance(
                actor_path, candidate_path, path_relevance_radius,
                current_position)

        motion = self._actor_motion_state(
            actor_id, actor_type, current_position, actor_path,
            measured_lateral_velocity=true_lateral_velocity,
            measured_forward_velocity=true_forward_velocity,
            measured_speed=actor_speed,
            trusted_motion=trusted_motion)
        if not np.isfinite(actor_speed):
            actor_speed = math.hypot(
                float(motion["lateral_velocity"]),
                float(motion["forward_velocity"]))

        # Blockage occupancy is deliberately narrower than collision relevance.
        # For vehicles, never use the bounding-box diagonal as a lateral
        # footprint: a long van in the adjacent lane would otherwise be
        # labelled as an ego-lane blocker.  CARLA topology is an additional
        # veto only for a box fully contained in a different non-junction lane.
        blocker_occupancy_radius = actor_radius
        blocker_occupancy_reason = "legacy_radial_occupancy"
        if actor_type == "vehicle":
            (current_path_relevant,
             blocker_occupancy_radius,
             blocker_occupancy_reason) = self._vehicle_keep_path_occupancy(
                current_position, candidate.path.points, actor_radius,
                current_diag, ego_actor)
        else:
            current_path_relevant = self._point_in_occupancy_corridor(
                current_position, candidate.path.points, actor_radius)
        time_to_clear = self._time_to_clear_occupancy_path(
            current_position, actor_path, candidate.path.points,
            blocker_occupancy_radius)
        current_clearance = (
            float(np.linalg.norm(current_position)) - combined_radius)
        common = dict(
            actor_id=actor_id, actor_type=actor_type, region=region,
            current_right=current_position[0],
            current_forward=current_position[1],
            current_clearance=current_clearance,
            current_source=current_diag["source"],
            carla_type_id=current_diag["carla_type_id"],
            current_world_xyz=current_diag["world_xyz"],
            prediction_first_xy=current_diag["prediction_first"],
            alignment_error=current_diag["alignment_error"],
            actor_radius=actor_radius, combined_radius=combined_radius,
            lateral_velocity=motion["lateral_velocity"],
            forward_velocity=motion["forward_velocity"],
            time_to_enter=motion["time_to_enter"],
            moving_toward_corridor=motion["moving_toward_corridor"],
            predicted_enters_swept=motion["predicted_enters_swept"],
            side_vru_watch=motion["side_vru_watch"],
            swept_lateral_distance=motion["swept_lateral_distance"],
            actor_speed=actor_speed,
            current_path_relevant=current_path_relevant,
            time_to_clear=time_to_clear,
            blocker_occupancy_radius=blocker_occupancy_radius,
            blocker_occupancy_reason=blocker_occupancy_reason,
            path_relevance_radius=path_relevance_radius,
            path_relevance_reason=path_relevance_reason)

        if (not enters_corridor and not rear_only and
                not motion["side_vru_watch"]):
            return ActorRisk(path_relevant=False, hard_relevant=False,
                             reason="not_in_candidate_corridor", **common)

        distances = np.linalg.norm(candidate_path - actor_path, axis=1)
        clearances = distances - combined_radius
        min_index = int(np.argmin(clearances))
        min_clearance = float(clearances[min_index])
        warning_ttc = self._first_threshold_ttc(
            clearances, self.conflict_clearance, self.prediction_dt,
            self.prediction_start_at_zero)
        admissible_ttc = self._first_threshold_ttc(
            clearances, self.admissible_clearance, self.prediction_dt,
            self.prediction_start_at_zero)
        collision_ttc = self._first_threshold_ttc(
            clearances, self.collision_clearance, self.prediction_dt,
            self.prediction_start_at_zero)
        clearance_drop = float(clearances[0]) - min_clearance
        closing = bool(min_index > 0 and clearance_drop >= self.closing_delta)
        confidence = self._prediction_confidence(prediction)
        max_risk = 0.0
        for index in range(clearances.shape[0]):
            time_s = ((float(index) if self.prediction_start_at_zero
                       else float(index + 1)) * self.prediction_dt)
            spatial = math.exp(
                -float(clearances[index]) / max(self.risk_sigma, 1e-3))
            temporal = math.exp(-self.time_decay * time_s)
            max_risk = max(max_risk, confidence * spatial * temporal)

        hard_relevant = False
        hard_violation = False
        rear_soft_risk = 0.0
        reason = "soft_only"
        is_rear = region.startswith("rear")

        if candidate.path.lane_change:
            (hard_relevant, hard_violation, rear_soft_risk,
             reason) = self._lane_change_actor_rule(
                actor_type, region, current_position[0], enters_corridor,
                min_clearance, warning_ttc, collision_ttc,
                candidate.path.side)
            if (is_rear and actor_type == "vehicle" and
                    not hard_relevant):
                rear_soft_risk = max_risk * self.rear_soft_weight
        elif is_rear:
            rear_soft_risk = max_risk * self.rear_soft_weight
            if (actor_type == "vehicle" and
                    candidate.profile.kind in
                    ("stop", "wait_then_go", "decelerate")):
                hard_relevant = bool(
                    enters_corridor and warning_ttc < self.rear_emergency_ttc)
                hard_violation = hard_relevant
                reason = ("extreme_rear_ttc_hard_check" if hard_relevant
                          else "rear_stop_decel_soft_cost")
            else:
                reason = ("rear_keep_go_soft_cost" if actor_type == "vehicle"
                          else "rear_vru_soft_only")
        elif enters_corridor:
            hard_relevant = True
            hard_violation = bool(
                np.isfinite(collision_ttc) or
                min_clearance <= self.collision_clearance)
            reason = "front_cross_hard_check"
        elif motion["side_vru_watch"]:
            reason = "side_vru_pre_corridor_watch"

        return ActorRisk(
            min_clearance=min_clearance, min_ttc=admissible_ttc,
            warning_ttc=warning_ttc, admissible_ttc=admissible_ttc,
            collision_ttc=collision_ttc, max_risk=max_risk,
            closing=closing, path_relevant=enters_corridor,
            hard_relevant=hard_relevant, hard_violation=hard_violation,
            rear_soft_risk=rear_soft_risk, reason=reason, **common)

    def _base__evaluate_candidate(self, candidate, predictions, ego_actor=None):
        actor_risks = []
        for prediction in predictions or []:
            risk = self._risk_against_actor(
                candidate, prediction, ego_actor=ego_actor)
            if risk is not None:
                actor_risks.append(risk)
        front_observed = [
            item for item in actor_risks
            if item.current_forward >= 0.0 and
            item.current_forward <= self.warning_horizon_s * 6.0]
        closest_front = (
            min(front_observed,
                key=lambda item: math.hypot(
                    item.current_right, item.current_forward))
            if front_observed else ActorRisk())
        relevant = [
            item for item in actor_risks
            if item.path_relevant or item.rear_soft_risk > 0.0 or
            item.side_vru_watch]
        if not relevant:
            candidate.metrics = TrajectoryMetrics(
                closest_front_actor=closest_front,
                actor_risks=actor_risks)
            return candidate

        hard_relevant = [item for item in relevant if item.hard_relevant]
        hard_violations = [item for item in hard_relevant
                           if item.hard_violation]
        global_min_clearance = min(item.min_clearance for item in relevant)
        global_finite_ttc = [item.warning_ttc for item in relevant
                             if np.isfinite(item.warning_ttc)]
        global_min_ttc = (min(global_finite_ttc) if global_finite_ttc
                          else float("inf"))
        global_max_risk = max(item.max_risk for item in relevant)

        if hard_relevant:
            hard_min_clearance = min(
                item.min_clearance for item in hard_relevant)
            warning_values = [item.warning_ttc for item in hard_relevant
                              if np.isfinite(item.warning_ttc)]
            admissible_values = [item.admissible_ttc for item in hard_relevant
                                 if np.isfinite(item.admissible_ttc)]
            collision_values = [item.collision_ttc for item in hard_relevant
                                if np.isfinite(item.collision_ttc)]
            hard_warning_ttc = (min(warning_values) if warning_values
                                else float("inf"))
            hard_admissible_ttc = (min(admissible_values) if admissible_values
                                   else float("inf"))
            hard_collision_ttc = (min(collision_values) if collision_values
                                  else float("inf"))
            hard_max_risk = max(item.max_risk for item in hard_relevant)
            hard_critical = min(
                hard_relevant,
                key=lambda item: (
                    0 if item.hard_violation else 1,
                    item.min_clearance, item.collision_ttc,
                    item.admissible_ttc, -item.max_risk))
        else:
            hard_min_clearance = float("inf")
            hard_warning_ttc = float("inf")
            hard_admissible_ttc = float("inf")
            hard_collision_ttc = float("inf")
            hard_max_risk = 0.0
            hard_critical = None

        rear_soft_risk = sum(item.rear_soft_risk for item in relevant)
        collision_free = bool(
            not hard_violations and not np.isfinite(hard_collision_ttc) and
            all(item.min_clearance > self.collision_clearance
                for item in hard_relevant))
        admissible_safe = bool(
            collision_free and all(
                item.min_clearance >= self.admissible_clearance and
                item.admissible_ttc >= self.admissible_ttc and
                item.max_risk <= self.admissible_risk
                for item in hard_relevant))
        preferred_safe = bool(
            collision_free and all(
                item.min_clearance >= self.safe_clearance and
                item.warning_ttc >= self.safe_ttc and
                item.max_risk <= self.safe_risk
                for item in hard_relevant))
        global_critical = min(
            relevant,
            key=lambda item: (
                0 if item.hard_violation else 1,
                item.min_clearance, item.warning_ttc, -item.max_risk))
        critical = hard_critical if hard_critical is not None else global_critical
        candidate.metrics = TrajectoryMetrics(
            collision_free=collision_free,
            admissible_safe=admissible_safe,
            preferred_safe=preferred_safe,
            min_clearance=hard_min_clearance,
            min_ttc=hard_admissible_ttc,
            hard_warning_ttc=hard_warning_ttc,
            hard_admissible_ttc=hard_admissible_ttc,
            hard_collision_ttc=hard_collision_ttc,
            max_risk=hard_max_risk,
            global_min_clearance=global_min_clearance,
            global_min_ttc=global_min_ttc,
            global_max_risk=global_max_risk,
            rear_soft_risk=rear_soft_risk,
            hard_violation_count=len(hard_violations),
            relevant_actor_count=len(relevant),
            critical_actor=critical,
            global_critical_actor=global_critical,
            closest_front_actor=closest_front,
            actor_risks=actor_risks)
        return candidate

    def _base__evaluate_all(self, candidates, predictions, ego_actor=None):
        for candidate in candidates:
            self._evaluate_candidate(candidate, predictions, ego_actor=ego_actor)
            self._candidate_cost(candidate)
        return candidates

    def _base__persistent_blocker_assessment(self, baseline, ego_speed, desired_speed=None):
        """Detect a path-progress blocker from short motion trend + T_clear.

        The primary evidence is predicted time-to-clear and speed deficit.
        Observed duration only confirms stability over a short (~0.8 s) window;
        it is not a long wait prerequisite.
        """
        desired = max(
            float(self.desired_speed if desired_speed is None else desired_speed),
            float(ego_speed), 0.1)
        best = None
        seen_ids = set()
        for actor in baseline.metrics.actor_risks:
            if actor.actor_type not in ("pedestrian", "bicycle", "vehicle"):
                continue
            if not actor.current_path_relevant:
                continue
            if actor.current_forward <= 0.3 or actor.current_forward > self.blocker_forward_range:
                continue
            # A long route reference is a safety fallback when the native
            # MotionNet path collapses, but it must not by itself create an
            # indefinite efficiency HOLD.  Keep full authority for native-keep
            # blockers and for route-only actors with an actual predicted or
            # hard/admissible conflict.  Otherwise normal L0/L1/L2 collision
            # checking remains active while the planner is allowed to refresh
            # its path instead of being frozen by a future branch.
            route_reference_only = bool(
                actor.route_reference_path_relevant and
                not actor.native_keep_path_relevant and
                actor.blocker_occupancy_reason ==
                "straight_ahead_route_reference_fallback")
            route_reference_conflict = bool(
                actor.hard_violation or actor.hard_relevant or
                actor.predicted_enters_swept or
                actor.moving_toward_corridor or
                np.isfinite(actor.admissible_ttc) or
                np.isfinite(actor.collision_ttc))
            if route_reference_only and not route_reference_conflict:
                continue
            seen_ids.add(actor.actor_id)
            speed = actor.actor_speed
            if not np.isfinite(speed):
                speed = math.hypot(actor.lateral_velocity, actor.forward_velocity)
            t_clear = actor.time_to_clear
            clears_soon = bool(
                np.isfinite(t_clear) and
                t_clear <= self.blocker_clear_time_threshold)

            lateral_crossing = bool(
                abs(actor.lateral_velocity) >= self.blocker_crossing_lateral_speed or
                actor.moving_toward_corridor)
            if actor.actor_type == "pedestrian":
                speed_deficit = desired - speed
                raw = bool(
                    not clears_soon and not lateral_crossing and
                    (speed <= self.blocker_stationary_speed or
                     speed_deficit >= self.blocker_slow_speed_deficit))
                kind = ("stationary_pedestrian" if
                        speed <= self.blocker_stationary_speed else
                        "slow_pedestrian")
            elif actor.actor_type == "bicycle":
                speed_deficit = desired - speed
                raw = bool(
                    not clears_soon and not lateral_crossing and
                    (speed <= self.blocker_stationary_speed or
                     speed_deficit >= self.blocker_slow_speed_deficit))
                kind = "slow_bicycle"
            else:
                speed_deficit = desired - speed
                raw = bool(
                    not clears_soon and
                    speed_deficit >= self.blocker_slow_speed_deficit)
                kind = "slow_vehicle"

            duration, confirmed = self._blocker_track_update(actor, raw, kind)
            # A pedestrian/bicycle that has just triggered the ghost-VRU
            # intervention is not immediately re-labelled as a long-term
            # obstacle.  First let the crossing interaction settle.  Promotion
            # requires twice the normal persistence window, a nearly stopped
            # ego, and a genuinely stationary VRU.  No new configurable timing
            # parameter is introduced.
            if (raw and actor.actor_type in ("pedestrian", "bicycle") and
                    self._vru_intervention_actor_id == actor.actor_id):
                required_duration = 2.0 * float(self.blocker_confirm_time)
                confirmed = bool(
                    duration >= required_duration and
                    float(ego_speed) <= self.blocker_stopped_ego_speed and
                    np.isfinite(speed) and
                    speed <= self.blocker_stationary_speed and
                    not actor.moving_toward_corridor and
                    abs(float(actor.lateral_velocity)) <
                    self.blocker_crossing_lateral_speed)
            actor.blocker_candidate = raw
            actor.blocker_confirmed = confirmed
            actor.blocker_kind = kind if raw else "none"
            actor.blocker_duration = duration
            if not raw:
                continue

            predicted_delay = (
                max(0.0, float(t_clear)) if np.isfinite(t_clear)
                else float("inf"))
            urgency = (
                1 if confirmed else 0,
                -actor.current_forward)
            data = {
                "actor": actor,
                "confirmed": confirmed,
                "kind": kind,
                "duration": duration,
                "time_to_clear": t_clear,
                "predicted_delay": predicted_delay,
                "delay_cost": 0.0,
                "actor_speed": speed,
                "desired_speed": desired,
                "occupancy_radius": actor.blocker_occupancy_radius,
                "occupancy_reason": actor.blocker_occupancy_reason,
            }
            if best is None or urgency > best[0]:
                best = (urgency, data)

        # Drop stale tracks for actors that disappeared from the keep path.
        for actor_id in list(self._blocker_tracks.keys()):
            track = self._blocker_tracks.get(actor_id, {})
            if (actor_id not in seen_ids and
                    self._motion_timestamp() - float(track.get("last", 0.0)) >
                    max(self.blocker_confirm_time, self.decision_dt) * 2.0):
                self._blocker_tracks.pop(actor_id, None)

        if best is None:
            return None, {"confirmed": False, "reason": "none"}
        diag = dict(best[1])
        diag["reason"] = (
            "persistent_blocker_confirmed" if diag["confirmed"]
            else "persistent_blocker_shadow_confirmation")
        return diag["actor"], diag

    def _base__generate_lane_trajectory_candidates(self, raw_path, ego_actor,
                                             allowed_sides=("left", "right")):
        trajectories = []

        # During an already committed manoeuvre, generate the PRIMARY
        # continuation directly from the cached target topology.  Do not ask
        # "what is left/right of the lane CARLA projects me onto this frame?"
        # because a boundary-straddling ego may flip from source A to target B;
        # another get_left_lane() would then incorrectly construct B->C and
        # make the real committed B candidate disappear.
        if self._lane_change_execution_active():
            committed, committed_reason = (
                self._build_committed_target_continuation_path(
                    raw_path, ego_actor))
            self._lane_generation_diag["committed_target"] = committed_reason
            if committed is not None:
                for profile in self._motion_profiles_for_path(committed):
                    trajectories.append(self._combine_path_profile(
                        committed, profile))

        # Keep ordinary adjacent candidates as secondary diagnostics / a legal
        # forward-return escape path.  Selection remains locked to the cached
        # target, so these candidates can no longer redefine the manoeuvre.
        for side in ("left", "right"):
            if side not in tuple(allowed_sides or ()):
                self._lane_generation_diag[side] = "gate_side_not_allowed"
                continue
            candidate, reason = self._build_lane_change_path(
                raw_path, ego_actor, side)
            self._lane_generation_diag[side] = reason
            if candidate is None:
                continue
            for profile in self._motion_profiles_for_path(candidate):
                trajectories.append(self._combine_path_profile(
                    candidate, profile))
        return trajectories

    def _search_junction_connector(self, raw_path, ego_actor):
        _, transform, start, _ = self._current_waypoint_and_transform(ego_actor)
        if start is None or len(raw_path) < 2:
            return None
        reference = self._local_to_world(raw_path, transform)
        heading = reference[-1] - reference[-2]
        heading /= max(np.linalg.norm(heading), 1e-6)
        depth_limit = min(40, max(8, int(np.sum(np.linalg.norm(
            np.diff(reference, axis=0), axis=1))) + 6))
        beam = [(start, [])]
        finalists = []
        for depth in range(depth_limit):
            expanded = []
            for wp, chain in beam:
                try:
                    options = wp.next(1.0)
                except Exception:
                    options = []
                for nxt in options:
                    if not self._lane_type_is_driving(nxt) or self._direction_dot(wp, nxt) < .7:
                        continue
                    key = (self._lane_key(nxt), round(float(getattr(nxt, 's', 0)), 1))
                    if any(k == key for k, _ in chain):
                        continue
                    xy = np.array([nxt.transform.location.x, nxt.transform.location.y])
                    terminal_error = float(np.linalg.norm(xy - reference[-1]))
                    path_error = float(np.min(np.linalg.norm(reference - xy, axis=1)))
                    if path_error > 6.:
                        continue
                    new_chain = chain + [(key, nxt)]
                    f = nxt.transform.get_forward_vector()
                    aligned = f.x * heading[0] + f.y * heading[1] > .85
                    if len(new_chain) >= 4 and terminal_error < 2.0 and aligned:
                        finalists.append((terminal_error + .01 * len(new_chain), new_chain))
                    expanded.append((terminal_error + path_error, nxt, new_chain))
            beam = [(wp, chain) for _, wp, chain in sorted(expanded, key=lambda x: x[0])[:8]]
            if not beam:
                break
        for _, chain in sorted(finalists, key=lambda x: x[0]):
            world = np.array([[w.transform.location.x, w.transform.location.y] for _, w in chain])
            local = self._world_to_local(world, transform)
            # Exclude the unchanged blocked route: the search must discover a
            # physically distinct connector, yet converge to the same goal.
            raw_dist = np.min(np.linalg.norm(local[:, None] - raw_path[None, :], axis=2), axis=1)
            if np.max(raw_dist) < 1.0 or local[0, 1] < -.25:
                continue
            resampled = self._resample_by_progress(np.vstack([np.zeros((1, 2)), local]),
                                                   np.linspace(.1, 1., len(raw_path)))
            mid = len(resampled) // 2
            side = 'right' if resampled[mid, 0] > raw_path[mid, 0] else 'left'
            end = chain[-1][1]
            return PathCandidate(side, resampled, side=side, lane_change=True,
                target_lane_id=end.lane_id, target_lane_key=self._lane_key(end),
                route_cost=float(np.linalg.norm(world[-1] - reference[-1]) / 2.),
                reason='forward_connector_rejoins_route')
        return None

    def _release_stale_source_commitment(self, baseline, speed):
        if not self._lane_change_execution_active():
            self._release_source_since = None
            return
        _, _, wp, _ = self._current_waypoint_and_transform(self._current_ego_actor)
        in_source = (self._lane_change_progress_stage(self._current_ego_actor) == 'source'
                     and wp is not None and self._ego_centered_in_lane(self._current_ego_actor, wp))
        if (in_source and speed < .3 and self._paused_since is not None and
                self._motion_timestamp() - self._paused_since >= 2.):
            # Safe physical abort while still centred in the source lane.
            # Discard the lost target snapshot and search BOTH sides again.
            self._clear_lane_change_execution(aborted=True)
            self._blocker_pending_lane_side = None
            self._blocker_pending_lane_frames = 0
            self._lane_topology_snapshot = None
            self._connector_path = None
            self._paused_since = None
            return
        owner = self._actor_risk_by_id(baseline.metrics, self._bypass_executing_actor_id)
        clear = (owner is None or not owner.current_path_relevant or
                 (owner.forward_velocity > .3 and self._follow_candidate is not None))
        safe_keep = baseline.metrics.admissible_safe or self._follow_candidate is not None
        ready = in_source and clear and safe_keep
        now = self._motion_timestamp()
        if not ready:
            self._release_source_since = None
        elif self._release_source_since is None:
            self._release_source_since = now
        elif now - self._release_source_since >= .6:
            self._clear_lane_change_execution(aborted=True)
            self._blocker_pending_lane_side = None
            self._blocker_pending_lane_frames = 0
            self._release_source_since = None
            self._lane_topology_snapshot = None
            self._last_final_reason = 'source_commitment_released_for_follow'

    def _base__choose_blocker_candidate(self, candidates, blocker, blocker_diag, commit=False,
                                  update_confirmation=True):
        """Select a safe efficiency bypass using the existing lane candidates.

        Diagnostics are explicit: an empty physical lane can still fail because
        generation, legality, route, rear traffic, or blocker clearance rejected
        its trajectory. The returned reason records which stage rejected it.
        """
        if self._blocker_pending_actor_id != blocker.actor_id:
            self._blocker_pending_actor_id = blocker.actor_id
            self._blocker_pending_lane_side = None
            self._blocker_pending_lane_frames = 0
        if (self._bypass_committed_actor_id is not None and
                self._bypass_committed_actor_id != blocker.actor_id):
            self._bypass_committed_actor_id = None
            self._bypass_committed_side = None
            self._bypass_committed_target_key = None
            self._bypass_committed_target_lane_id = None

        safe_keep = [
            item for item in candidates
            if not item.path.lane_change and item.metrics.admissible_safe]
        lane_diag = {
            "generation": dict(self._lane_generation_diag),
            "candidates": {},
        }
        safe_lane = []
        for item in candidates:
            if not item.path.lane_change:
                continue
            reject = self._blocker_lane_candidate_reject_reason(item, blocker)
            item.lane_reject_reason = reject
            actor = item.metrics.critical_actor
            lane_diag["candidates"][item.name] = {
                "side": item.path.side,
                "admissible": bool(item.metrics.admissible_safe),
                "reject": reject,
                "critical_actor": actor.actor_id,
                "critical_reason": actor.reason,
                "min_clearance": item.metrics.hard_min_clearance,
                "warning_ttc": item.metrics.hard_warning_ttc,
            }
            if reject == "ok":
                safe_lane.append(item)
        self._last_lane_diag = lane_diag

        for item in candidates:
            item.blocker_actor_id = blocker.actor_id
            item.blockage_delay_cost = 0.0
            item.blockage_adjusted_cost = item.cost

        stop_keep = [item for item in safe_keep if item.profile.kind == "stop"]
        blocker_speed = blocker_diag.get("actor_speed", blocker.actor_speed)
        stationary_or_vru_hold = bool(
            blocker.actor_type == "pedestrian" or
            (np.isfinite(blocker_speed) and
             blocker_speed <= self.blocker_stationary_speed))
        moving_keep = [item for item in safe_keep
                       if item.profile.kind == "decelerate"]
        if stationary_or_vru_hold and stop_keep:
            fallback_keep = min(stop_keep, key=lambda item: item.cost)
        else:
            fallback_keep = min(safe_keep, key=lambda item: item.cost) if safe_keep else None
        # If a legal lane exists but confirmation is still accumulating, keep
        # moving with the mildest safe deceleration instead of stopping just
        # to verify the manoeuvre.
        confirmation_keep = (
            min(moving_keep,
                key=lambda item: (abs(item.profile.end_progress - 0.70), item.cost))
            if moving_keep else fallback_keep)
        best_lane = (
            min(safe_lane, key=lambda item: item.cost)
            if safe_lane else None)

        if best_lane is None:
            self._blocker_pending_lane_side = None
            self._blocker_pending_lane_frames = 0
            side_reasons = []
            for side in ("left", "right"):
                generated = self._lane_generation_diag.get(side, "unknown")
                matching = [
                    (name, data["reject"])
                    for name, data in lane_diag["candidates"].items()
                    if data["side"] == side]
                if matching:
                    summary = ",".join("{}={}".format(name, reason)
                                       for name, reason in matching)
                else:
                    summary = "generation={}".format(generated)
                side_reasons.append("{}[{}]".format(side, summary))
            return (fallback_keep,
                    "blocker_no_safe_lane_candidate:" + ";".join(side_reasons),
                    None)

        side = best_lane.path.side
        if update_confirmation:
            if side == self._blocker_pending_lane_side:
                self._blocker_pending_lane_frames += 1
            else:
                self._blocker_pending_lane_side = side
                self._blocker_pending_lane_frames = 1

        if (not blocker_diag.get("confirmed", False) or
                self._blocker_pending_lane_frames < self.blocker_lane_confirm_frames):
            return confirmation_keep, "blocker_shadow_lane_confirmation", best_lane

        if not commit:
            return best_lane, "blocker_lane_ready_shadow", best_lane

        feasible, required_forward, feasibility_reason = (
            self._bypass_lane_change_required_forward(best_lane, blocker))
        if not feasible:
            # A side lane can be legal/safe yet still be too late to reach
            # before the blocker.  Do not launch a half-finished lateral move.
            return (fallback_keep,
                    "blocker_bypass_insufficient_forward_room:" +
                    feasibility_reason,
                    best_lane)

        self._commit_manoeuvre(
            best_lane, blocker_actor_id=blocker.actor_id)
        self._blocker_pending_lane_side = None
        self._blocker_pending_lane_frames = 0
        self._blocked_hold_actor_id = None
        self._blocked_hold_clear_frames = 0
        self._blocked_hold_status = "released_by_bypass"
        return best_lane, "persistent_blocker_bypass_confirmed", best_lane

    def _base__make_result(self, level, state, mode, reason, selected, baseline,
                     candidates, safe_candidates, shadow_best, ego_speed):
        self.level = int(level)
        self.state = str(state)
        self._latch_vru_from_executed_level(level, baseline)
        self.tracker.update(ego_speed, level, state, selected, baseline)
        result = DecisionResult(
            level=level, state=state, execution_mode=mode, reason=reason,
            selected=selected, baseline=baseline, candidates=candidates,
            safe_candidates=safe_candidates, shadow_best=shadow_best,
            release_frames=self.release_frames,
            release_required=self.release_confirm_frames,
            cumulative_metrics=self.tracker.summary())
        # ``selected`` and all risk calculations remain in the single
        # TrustRisk internal frame [right,+forward]. Only the public waypoints
        # sent back to V2X_Controller are converted to V2Xverse native frame.
        result.internal_waypoints = np.asarray(
            result.waypoints, dtype=np.float32).copy()
        result.waypoints = self._trustrisk_to_planner(
            result.internal_waypoints)
        result.internal_waypoint_frame = "right_forward"
        result.output_waypoint_frame = self.planner_coord_order
        result.hold_actor_id = self._blocked_hold_actor_id
        result.hold_clear_frames = self._blocked_hold_clear_frames
        result.hold_clear_required = self.blocker_hold_clear_frames
        result.hold_status = self._blocked_hold_status
        result.hold_actor_region = str(
            getattr(self._blocked_hold_last_actor, "region", "unknown"))
        result.hold_actor_forward = float(
            getattr(self._blocked_hold_last_actor, "current_forward", 0.0))
        result.hold_actor_path_relevant = bool(
            getattr(self._blocked_hold_last_actor,
                    "current_path_relevant", False))
        self._record_and_maybe_dump(result, ego_speed)
        return result


    def record_applied_control(self, steer, throttle, brake, **kwargs):
        self._applied = dict(steer=float(steer), throttle=float(throttle), brake=float(brake))
        if os.environ.get('TRUSTRISK_EXECUTION_TRACE', '0') != '1':
            return
        result = getattr(self, '_last_result', None)
        if result is None:
            return
        trace = dict(timestamp=self._current_timestamp,
            control_step=kwargs.get('control_step'), ego_speed=self._current_ego_speed,
            reason=result.reason, level=result.level, mode=result.control_mode,
            command_speed=result.command_speed, applied_control=self._applied,
            raw_native_waypoints=self._raw_for_trace,
            selected_native_waypoints=result.waypoints,
            selected_metrics=result.selected.metrics.to_dict(),
            prediction_dt=self.prediction_dt, prediction_start_at_zero=False,
            planner_target=getattr(self,'_planner_target',None),
            planner_command=getattr(self,'_planner_command',None),
            lateral_authority=result.lateral_authority, road_check=result.road_check,
            nominal_steer=self._nominal_steer, nominal_curvature=self._nominal_curvature,
            route_reference=self._route_reference, route_reference_reason=getattr(self,'_reference_reason',''),
            blocker_diag=self._last_blocker_diag, lane_generation=self._lane_generation_diag,
            lane_rejections=self._last_lane_diag,
            predictions=[dict(track_id=self._prediction_actor_id(p),
                positions=self._prediction_positions(p), source=getattr(p, 'source', ''),
                label=getattr(p, 'label', None), metadata=getattr(p, 'metadata', {}))
                for p in self._physical_predictions])
        try:
            pose = self._current_ego_actor.get_transform()
            trace['carla_frame'] = self._current_ego_actor.get_world().get_snapshot().frame
            trace['ego_pose'] = dict(x=pose.location.x, y=pose.location.y,
                                     z=pose.location.z, yaw=pose.rotation.yaw)
        except Exception:
            pass
        try:
            self.debug_log_dir.mkdir(parents=True, exist_ok=True)
            filename = self.debug_log_dir / 'execution_{}.jsonl'.format(
                getattr(self._current_ego_actor, 'id', 'ego'))
            with filename.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(self._json_safe(trace), allow_nan=False) + '\n')
        except (OSError, ValueError, TypeError) as exc:
            if not getattr(self, '_trace_error_reported', False):
                print('[TrustRisk trace error] {}'.format(exc))
                self._trace_error_reported = True

    def _base_step(self, raw_waypoints, predictions, ego_speed,
             timestamp=None, ego_actor=None, desired_speed=None,
             planner_target=None, planner_command=None,
             planner_resynced=False):
        self._current_timestamp = timestamp
        try:
            self._current_frame_time = float(timestamp)
        except (TypeError, ValueError):
            self._synthetic_time += float(self.decision_dt)
            self._current_frame_time = self._synthetic_time
        self._current_ego_actor = ego_actor
        self._current_ego_speed = float(ego_speed)
        self._carla_state_cache = {}
        self._motion_state_cache = {}
        self._blocker_path_topology_cache = {}
        raw_native_path = self._normalize_waypoints(raw_waypoints)
        raw_path = self._planner_to_trustrisk(raw_native_path)
        self._update_lane_change_state(ego_actor)
        if self._post_bypass_active and bool(planner_resynced):
            self._post_bypass_route_resynced = True

        # Phase A -- passive observation + keep-only safety evaluation.
        # The observer cannot initiate L1/L2/L3 or a lane change. This is the
        # hard separation between "knowing a lane exists" and "using it".
        self._update_passive_lane_topology_snapshot(ego_actor)
        self._reset_lane_generation_diag("gate_not_opened")
        candidates = self._generate_keep_trajectory_candidates(raw_path)
        self._evaluate_all(candidates, predictions, ego_actor=ego_actor)
        baseline = self._baseline(candidates)

        # Classify hazards using keep only. Lane availability therefore cannot
        # manufacture L2; it can only answer an L2/L3 problem after one exists.
        side_level, side_actor, side_diag = self._side_vru_assessment(
            baseline, ego_speed)
        side_level, side_actor, side_diag = self._apply_vru_intervention_continuity(
            baseline, side_level, side_actor, side_diag)
        worsening = self._update_l2_hazard_monitor(
            side_actor if side_level >= LEVEL_REPLAN else None)
        blocker, blocker_diag = self._persistent_blocker_assessment(
            baseline, ego_speed, desired_speed=desired_speed)

        # After a blocker bypass has PHYSICALLY completed, the same actor must
        # not immediately reacquire longitudinal stop authority merely because
        # the planner reference path lags one cycle behind the actual lane.
        # Suppress only while the ego is verifiably on the completed target
        # lane; a different blocker is never suppressed.
        if (blocker is not None and
                self._bypass_committed_actor_id == blocker.actor_id):
            current_key, current_id = self._current_lane_identity(ego_actor)
            on_completed_target = bool(
                (self._bypass_committed_target_key is not None and
                 current_key == self._bypass_committed_target_key) or
                (self._bypass_committed_target_lane_id is not None and
                 current_id == self._bypass_committed_target_lane_id))
            if on_completed_target:
                blocker_diag = dict(blocker_diag)
                blocker_diag["reason"] = "same_blocker_ignored_after_completed_bypass"
                blocker_diag["confirmed"] = False
                blocker = None

        self._last_blocker_diag = blocker_diag

        # Historical HOLD is identity memory only. Revalidate it against this
        # cycle's freshly confirmed persistent blocker; otherwise release it in
        # the same cycle instead of allowing stale geometry to keep braking.
        hold_freshness = self._refresh_blocked_hold(
            baseline, blocker, blocker_diag)

        # Phase B -- generate lateral alternatives only when the state machine
        # has a genuine non-L0 need, a valid BLOCKED_HOLD, or must continue an
        # already committed manoeuvre. L0 never reaches this branch for a new
        # lane change.
        lane_open, lane_sides, lane_gate_reason = self._lane_generation_gate(
            baseline, blocker, blocker_diag, side_level, side_actor,
            hold_freshness)
        self._lane_candidate_gate = lane_gate_reason
        if lane_open:
            lane_candidates = self._generate_lane_trajectory_candidates(
                raw_path, ego_actor, allowed_sides=lane_sides)
            self._evaluate_all(
                lane_candidates, predictions, ego_actor=ego_actor)
            candidates.extend(lane_candidates)
        else:
            self._lane_generation_diag["left"] = lane_gate_reason
            self._lane_generation_diag["right"] = lane_gate_reason

        blocker_shadow = None
        blocker_shadow_reason = "none"
        if blocker is not None and lane_open:
            _, blocker_shadow_reason, blocker_shadow = self._choose_blocker_candidate(
                candidates, blocker, blocker_diag, commit=False)

        # 2) Safety preemption and BLOCKED_HOLD are mutually ordered.
        # A new/moving immediate hazard must re-enter L3 even while a
        # historical blocker is held. The same stationary blocker, once the
        # ego is stopped, may downgrade from L3 to L2 BLOCKED_HOLD.
        immediate_actor = self._immediate_takeover_actor(
            baseline, ego_speed)
        side_immediate = bool(side_level >= LEVEL_TAKEOVER)

        # BLOCKED_HOLD remains bound to the actor that originally caused it.
        # A different non-immediate blocker cannot silently replace that actor.
        # Only when no hold actor exists (e.g. the first stopped L3 frame) may
        # the current confirmed blocker become the hold owner.
        if (self._blocked_hold_actor_id is not None and
                hold_freshness.get("valid", False)):
            hold_blocker = hold_freshness.get("actor")
            hold_blocker_diag = {
                "confirmed": True,
                "actor_speed": hold_blocker.actor_speed,
                "duration": hold_blocker.blocker_duration,
                "time_to_clear": hold_blocker.time_to_clear,
                "reason": "existing_hold_actor_fresh",
            }
            hold_context = True
        elif (self._blocked_hold_actor_id is None and
                self.state in (STATE_TAKEOVER, STATE_HOLD)):
            hold_blocker = blocker
            hold_blocker_diag = blocker_diag
            hold_context = bool(hold_blocker is not None)
        else:
            hold_blocker = None
            hold_blocker_diag = {"confirmed": False, "reason": "no_hold_context"}
            hold_context = False

        blocker_hold_ready = bool(
            hold_blocker is not None and hold_context and
            self._blocker_hold_allowed(
                hold_blocker, hold_blocker_diag, ego_speed))
        same_stationary_blocker_immediate = bool(
            blocker_hold_ready and immediate_actor is not None and
            immediate_actor.actor_id == hold_blocker.actor_id and
            float(ego_speed) <= self.blocker_stopped_ego_speed)

        # A different/new immediate actor (or direct side-VRU emergency)
        # always preempts the efficiency/hold layer.
        if (not self._lane_change_execution_active() and
                not self._post_bypass_active and
                (side_immediate or
                 (immediate_actor is not None and
                  not same_stationary_blocker_immediate))):
            takeover, takeover_reason = self._takeover_execution(
                raw_path, predictions, baseline, blocker_shadow,
                ego_actor=ego_actor, ego_speed=ego_speed)
            self.release_frames = 0
            self.release_signature = None
            reason = (
                "ghost_vru_direct_l3:" + side_diag["reason"]
                if side_immediate else
                "priority_immediate_takeover:" + takeover_reason)
            return self._make_result(
                LEVEL_TAKEOVER, STATE_TAKEOVER, "emergency_brake",
                reason, takeover, baseline, candidates, [], blocker_shadow,
                ego_speed)

        # 3) Lateral bypass execution has continuous control ownership.
        # A passing vehicle in the committed target lane does NOT cancel the
        # bypass and does NOT hand control to L0.  The ego stops in place,
        # yields, preserves the same target, and resumes once that lane becomes
        # safe again.  Reverse is never generated.
        if self._lane_change_execution_active():
            if (self.lane_change_completion_pending and
                    not self._lane_change_returning_to_source):
                clearance_ok, completion_follow, clearance_reason = (
                    self._bypass_completion_clearance(
                        raw_path, predictions, ego_actor))
                if clearance_ok and completion_follow is not None:
                    self._clear_lane_change_execution(completed=True)
                    self.release_frames = 0
                    self.release_signature = None
                    return self._make_result(
                        LEVEL_REPLAN, STATE_REPLAN, "post_bypass_follow",
                        "target_lane_established_verified:" + clearance_reason,
                        completion_follow, baseline, candidates,
                        [item for item in candidates
                         if item.metrics.admissible_safe],
                        completion_follow, ego_speed)

                # Gate 1 says the ego is already physically established on
                # the committed target topology.  At this point do NOT keep
                # issuing a fresh lateral lane-change shape merely because the
                # original blocker is still ahead.  Follow the actual target
                # lane FORWARD until Gate 2 proves lateral clearance.  This
                # also prevents a passing rear/side vehicle from causing a
                # snap-back toward the source lane.
                target_follow = completion_follow
                target_follow_reason = "completion_guard_follow"
                if target_follow is None:
                    target_follow, target_follow_reason = (
                        self._target_established_forward_candidate(
                            raw_path, predictions, ego_actor))
                if target_follow is not None:
                    post_immediate = self._immediate_takeover_actor(
                        target_follow, ego_speed)
                    if post_immediate is None:
                        self.release_frames = 0
                        self.release_signature = None
                        return self._make_result(
                            LEVEL_REPLAN, STATE_REPLAN, "bypass_forward",
                            "bypass_completion_pending_continue_forward:" +
                            clearance_reason + ":" + target_follow_reason,
                            target_follow, baseline, candidates,
                            [item for item in candidates
                             if item.metrics.admissible_safe],
                            target_follow, ego_speed)

                self.release_frames = 0
                self.release_signature = None
                return self._bypass_pause_or_emergency(
                    raw_path, predictions, baseline, candidates,
                    ego_actor, ego_speed,
                    "bypass_completion_pending_pause_yield:" + clearance_reason)

            continued = self._locked_forward_candidate(candidates)
            if continued is not None:
                self.release_frames = 0
                self.release_signature = None
                mode = ("lane_return" if self._lane_change_returning_to_source
                        else "lane_change")
                reason = (
                    "bypass_forward_return_executing"
                    if self._lane_change_returning_to_source else
                    "persistent_blocker_bypass_executing")
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, mode, reason,
                    continued, baseline, candidates,
                    [item for item in candidates if item.metrics.admissible_safe],
                    continued, ego_speed)

            committed_state, committed_candidate = (
                self._committed_target_candidate_state(candidates))
            if committed_state == "missing":
                # A target trajectory that cannot be reconstructed is NOT the
                # same as target traffic being unsafe.  Keep ownership and
                # pause for re-anchoring; do not label this as yield-to-traffic
                # and do not clear/reinterpret the committed side.
                self.release_frames = 0
                self.release_signature = None
                anchor_reason = self._lane_generation_diag.get(
                    "committed_target", "unknown")
                return self._bypass_pause_or_emergency(
                    raw_path, predictions, baseline, candidates,
                    ego_actor, ego_speed,
                    "bypass_committed_target_anchor_recovery_pause:" +
                    str(anchor_reason))

            # At this point the committed target path exists but is currently
            # inadmissible.  This is a genuine target-lane/path safety conflict
            # (vehicle/bicycle/VRU), so pause/yield semantics are appropriate.

            # The committed target is temporarily unsafe (typically a rear/
            # side vehicle or bicycle passing through the target lane).  The
            # response depends on PHYSICAL progress, but the bypass commitment
            # is never cancelled here:
            #   - source/transitioning: stop and yield, then resume SAME target;
            #   - target_established: first try to continue FORWARD on the
            #     actual target topology.  Stop only if that forward path is
            #     itself unsafe.
            progress_stage = self._lane_change_progress_stage(ego_actor)
            if (not self._lane_change_returning_to_source and
                    progress_stage == "target_established"):
                established_follow, established_reason = (
                    self._target_established_forward_candidate(
                        raw_path, predictions, ego_actor))
                if established_follow is not None:
                    established_immediate = self._immediate_takeover_actor(
                        established_follow, ego_speed)
                    if established_immediate is None:
                        self.release_frames = 0
                        self.release_signature = None
                        return self._make_result(
                            LEVEL_REPLAN, STATE_REPLAN, "bypass_forward",
                            "bypass_target_unsafe_near_complete_continue_forward:" +
                            established_reason,
                            established_follow, baseline, candidates,
                            [item for item in candidates
                             if item.metrics.admissible_safe],
                            established_follow, ego_speed)

            self.release_frames = 0
            self.release_signature = None
            pause_reason = (
                "bypass_target_unsafe_early_pause_yield"
                if progress_stage == "source" else
                "bypass_target_unsafe_mid_pause_yield"
                if progress_stage == "transitioning" else
                "bypass_target_unsafe_near_complete_pause_yield")
            if committed_candidate is not None:
                critical = committed_candidate.metrics.critical_actor
                pause_reason += (
                    ":profile={}:critical={}/{}:pos=({:.2f},{:.2f})"
                    ":clearance={:.2f}:risk={}".format(
                        committed_candidate.profile.name,
                        critical.actor_id, critical.actor_type,
                        float(critical.current_right),
                        float(critical.current_forward),
                        float(critical.min_clearance),
                        str(critical.reason)))
            return self._bypass_pause_or_emergency(
                raw_path, predictions, baseline, candidates,
                ego_actor, ego_speed, pause_reason)

        # 3b) Physical bypass completion is not the same as planner handoff.
        # Keep forward control on the actual CARLA lane until (a) the original
        # blocker is behind the ego and (b) the native planner route is again
        # forward-topology aligned.  If the planner still points to the
        # original/source lane, safely merge back after passing the blocker.
        if self._post_bypass_active:
            blocker_passed, passed_reason = self._post_bypass_blocker_passed(
                ego_actor)
            planner_aligned, align_reason = self._planner_route_aligned(
                raw_path, ego_actor, planner_target=planner_target)

            if (blocker_passed and planner_aligned and
                    self._baseline_l0_allowed(baseline)):
                self._clear_post_bypass()
                self.release_frames = 0
                self.release_signature = None
                return self._make_result(
                    LEVEL_NORMAL, STATE_NORMAL, "planner",
                    "post_bypass_planner_rejoined:" + passed_reason + ":" + align_reason,
                    baseline, baseline, candidates,
                    [item for item in candidates if item.metrics.admissible_safe],
                    baseline, ego_speed)

            if blocker_passed:
                rejoin, rejoin_reason = self._post_bypass_return_candidate(
                    raw_path, predictions, ego_actor)
                if rejoin is not None and self._begin_post_bypass_rejoin(
                        rejoin, ego_actor):
                    self.release_frames = 0
                    self.release_signature = None
                    return self._make_result(
                        LEVEL_REPLAN, STATE_REPLAN, "lane_return",
                        "post_bypass_forward_rejoin_original_lane:" + rejoin_reason,
                        rejoin, baseline, candidates,
                        [item for item in candidates if item.metrics.admissible_safe],
                        rejoin, ego_speed)

                guarded_ready, guarded_reason = (
                    self._guarded_forward_handoff_ready(
                        baseline, planner_target=planner_target,
                        planner_command=planner_command,
                        planner_resynced=planner_resynced))
                if guarded_ready:
                    self._clear_post_bypass()
                    self.release_frames = 0
                    self.release_signature = None
                    return self._make_result(
                        LEVEL_NORMAL, STATE_NORMAL, "planner",
                        "post_bypass_guarded_forward_rejoined:" +
                        guarded_reason + ":" + rejoin_reason,
                        baseline, baseline, candidates,
                        [item for item in candidates
                         if item.metrics.admissible_safe],
                        baseline, ego_speed)

            follow, follow_reason = self._post_bypass_follow_candidate(
                raw_path, predictions, ego_actor,
                preserve_bypass_topology=not blocker_passed)
            if follow is not None:
                # Immediate collision semantics remain L3-only.  Otherwise a
                # target-lane pedestrian/vehicle conflict is an L2 yield: stop
                # on the committed lane, keep post-bypass ownership, and resume
                # forward follow after the actor clears.
                post_immediate = self._immediate_takeover_actor(
                    follow, ego_speed)
                if post_immediate is not None:
                    takeover, takeover_reason = self._takeover_execution(
                        follow.path.points, predictions, follow, None,
                        ego_actor=ego_actor, ego_speed=ego_speed)
                    self.release_frames = 0
                    self.release_signature = None
                    return self._make_result(
                        LEVEL_TAKEOVER, STATE_TAKEOVER, "emergency_brake",
                        "post_bypass_current_lane_immediate:" + takeover_reason,
                        takeover, baseline, candidates, [], follow, ego_speed)

                yield_actor, yield_reason = self._post_bypass_yield_actor(follow)
                if yield_actor is not None:
                    self.release_frames = 0
                    self.release_signature = None
                    return self._post_bypass_yield_or_emergency(
                        raw_path, predictions, baseline, candidates,
                        ego_actor, ego_speed,
                        "post_bypass_target_conflict_yield:" + yield_reason)

                self.release_frames = 0
                self.release_signature = None
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, "post_bypass_follow",
                    "post_bypass_wait_planner_alignment:" + passed_reason + ":" +
                    align_reason + ":" + follow_reason,
                    follow, baseline, candidates,
                    [item for item in candidates if item.metrics.admissible_safe],
                    follow, ego_speed)

            if (not blocker_passed and
                    ("target_anchor" in follow_reason or
                     "target_topology" in follow_reason)):
                self.release_frames = 0
                self.release_signature = None
                return self._bypass_pause_or_emergency(
                    raw_path, predictions, baseline, candidates,
                    ego_actor, ego_speed,
                    "post_bypass_target_anchor_lost_pause:" + follow_reason)

            # A temporarily unsafe committed forward path is not itself an L3
            # emergency.  Hold the target lane in L2 and retry.  If the actor is
            # already in immediate collision range, the helper escalates to L3.
            self.release_frames = 0
            self.release_signature = None
            return self._post_bypass_yield_or_emergency(
                raw_path, predictions, baseline, candidates,
                ego_actor, ego_speed,
                "post_bypass_no_safe_forward_path_yield:" + follow_reason)

        # Legacy compatibility branch.  With blocker_hold_clear_frames fixed
        # to one, a stale actor normally releases in the same cycle and never
        # reaches this branch.
        if (hold_freshness.get("pending_clear", False) and
                float(ego_speed) <= self.blocker_stopped_ego_speed):
            hold = self._bypass_pause_candidate(
                raw_path, predictions, ego_actor=ego_actor)
            return self._make_result(
                LEVEL_REPLAN, STATE_REPLAN, "hold",
                "l2_blocked_hold_clear_pending:{}:{}/{}".format(
                    hold_freshness.get("reason", "unknown"),
                    hold_freshness.get("clear_frames", 0),
                    self.blocker_hold_clear_frames),
                hold, baseline, candidates,
                [item for item in candidates if item.metrics.admissible_safe],
                blocker_shadow, ego_speed)

        # Once an emergency stop (or a junction pre-bypass stop) has controlled
        # a still-valid stationary blocker, L3 semantics end.  L2 HOLD uses a
        # controlled-stop trajectory; emergency_stop remains L3-only.
        if blocker_hold_ready:
            selected, choose_reason, shadow_lane = self._choose_blocker_candidate(
                candidates, hold_blocker, hold_blocker_diag, commit=True)
            if selected is not None and selected.path.lane_change:
                self.release_frames = 0
                self.release_signature = None
                self._blocked_hold_actor_id = None
                self._blocked_hold_clear_frames = 0
                self._blocked_hold_status = "released_by_bypass"
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, "lane_change",
                    "l2_blocked_bypass_after_stop:" + choose_reason,
                    selected, baseline, candidates,
                    [item for item in candidates if item.metrics.admissible_safe],
                    shadow_lane, ego_speed)
            self._blocked_hold_actor_id = hold_blocker.actor_id
            self._blocked_hold_clear_frames = 0
            self._blocked_hold_status = "valid"
            self._blocked_hold_last_actor = hold_blocker
            hold = self._bypass_pause_candidate(
                raw_path, predictions, ego_actor=ego_actor)
            self.release_frames = 0
            self.release_signature = None
            return self._make_result(
                LEVEL_REPLAN, STATE_REPLAN, "hold",
                "l2_blocked_hold_after_l3_stop:" + choose_reason,
                hold, baseline, candidates,
                [item for item in candidates if item.metrics.admissible_safe],
                shadow_lane, ego_speed)

        admissible = [item for item in candidates
                      if item.metrics.admissible_safe]
        preferred = [item for item in admissible
                     if item.metrics.preferred_safe]

        if not self._baseline_l1_allowed(baseline):
            admissible = [item for item in admissible if item is not baseline]
            preferred = [item for item in preferred if item is not baseline]

        safe_pool = preferred if preferred else admissible

        # 4) Original L3 recovery remains for non-blockage emergencies. HOLD
        # is no longer emitted as an independent state: while emergency stop
        # is still required the state remains TAKEOVER.
        if self.state in (STATE_TAKEOVER, STATE_HOLD):
            if side_level == LEVEL_REPLAN and side_actor is not None:
                shadow_pool = [
                    item for item in admissible
                    if item.moving and
                    self._candidate_l2_reserve(item, side_actor, ego_speed)]
                shadow_reason = "l3_side_vru_reserve_shadow"
            else:
                shadow_pool = [item for item in admissible if item.moving]
                shadow_reason = "l3_normal_recovery_shadow"
            selected, choose_reason = self._choose_shadow_moving_candidate(
                shadow_pool)
            choose_reason = shadow_reason + ":" + choose_reason
            release_candidate = (
                selected if selected is not None and selected.moving and
                selected.metrics.admissible_safe else None)
            if release_candidate is not None:
                # Recovery continuity is lateral/path-bound, not speed-profile
                # bound.  A safe keep candidate may alternate between cruise
                # and deceleration as the ego settles; resetting the release
                # counter on that harmless change can hold L3 forever.  A path,
                # side, or target-lane change still restarts confirmation.
                signature = self._release_candidate_signature(
                    release_candidate)
                if signature == self.release_signature:
                    self.release_frames += 1
                else:
                    self.release_signature = signature
                    self.release_frames = 1
            else:
                self.release_signature = None
                self.release_frames = 0
            if (release_candidate is not None and
                    self.release_frames >= self.release_confirm_frames):
                self._commit_manoeuvre(release_candidate)
                is_original_cruise = bool(
                    release_candidate.path.name == "keep" and
                    release_candidate.profile.name == "cruise")
                if is_original_cruise:
                    if side_level == LEVEL_WARNING:
                        return self._make_result(
                            LEVEL_WARNING, STATE_WARNING, "warning_only",
                            "l3_release_to_l1_warning:" + choose_reason,
                            release_candidate, baseline, candidates, safe_pool,
                            release_candidate, ego_speed)
                    if self._baseline_l0_allowed(baseline):
                        return self._make_result(
                            LEVEL_NORMAL, STATE_NORMAL, "planner",
                            "l3_release_to_l0_planner:" + choose_reason,
                            release_candidate, baseline, candidates, safe_pool,
                            release_candidate, ego_speed)
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, "recommended_trajectory",
                    "l3_safe_moving_trajectory_confirmed:" + choose_reason,
                    release_candidate, baseline, candidates, safe_pool,
                    release_candidate, ego_speed)
            takeover, takeover_reason = self._takeover_execution(
                raw_path, predictions, baseline, release_candidate,
                ego_actor=ego_actor, ego_speed=ego_speed)
            takeover_is_stop = takeover.profile.kind == "stop"
            if not takeover_is_stop:
                self._commit_manoeuvre(takeover)
            return self._make_result(
                LEVEL_TAKEOVER,
                STATE_TAKEOVER,
                "emergency_brake" if takeover_is_stop else "emergency_trajectory",
                "l3_shadow_planning_waits_for_safe_moving_trajectory:" +
                takeover_reason,
                takeover, baseline, candidates, safe_pool, selected, ego_speed)

        # 4b) Preserve future bypass room while classification is unresolved.
        # This is longitudinal-only and deliberately does NOT open the lateral
        # gate.  A moving ghost VRU is still handled by the side-VRU L2/L3
        # logic; once it becomes genuinely stationary, or a direct stationary
        # blocker is waiting for persistence confirmation, stop before consuming
        # the space needed for a later legal lane change.
        reserve_wait_actor, reserve_wait_reason = self._reserve_wait_selection(
            blocker, blocker_diag, side_actor, side_level)

        if (reserve_wait_actor is not None and
                reserve_wait_actor.current_forward <=
                self._manoeuvre_space_brake_trigger_distance(ego_speed)):
            reserve_stop = self._reserve_space_stop_candidate(
                raw_path, predictions, reserve_wait_actor, ego_actor=ego_actor)
            if reserve_stop.metrics.admissible_safe:
                self.release_frames = 0
                self.release_signature = None
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, "reserve_stop",
                    reserve_wait_reason,
                    reserve_stop, baseline, candidates,
                    [item for item in candidates if item.metrics.admissible_safe],
                    blocker_shadow or reserve_stop, ego_speed)

        # A non-VRU stationary blocker shadow may still be moving toward the
        # reserved stopping point while its short confirmation timer runs.
        # Slow longitudinally, but never generate a side-lane candidate before
        # confirmation.
        if (blocker is not None and
                not blocker_diag.get("confirmed", False) and
                blocker.current_forward <=
                self._manoeuvre_space_brake_trigger_distance(ego_speed)):
            reserve_decel = self._reserve_space_decel_candidate(
                candidates, blocker, ego_speed)
            if reserve_decel is not None:
                self.release_frames = 0
                self.release_signature = None
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, "reserve_decel",
                    "blocker_shadow_reserve_decel_only",
                    reserve_decel, baseline, candidates,
                    [item for item in candidates if item.metrics.admissible_safe],
                    blocker_shadow or reserve_decel, ego_speed)

        # 5) Control-ownership guard. L0 remains planner-owned for ordinary
        # safe driving.  The only pre-confirmation exception is the explicit
        # longitudinal reserve-space guard above; it can brake/hold but can
        # never generate or commit a lane change.
        if (self._baseline_l0_allowed(baseline) and
                side_level < LEVEL_REPLAN and
                not self._lane_change_execution_active() and
                not self._post_bypass_active and
                not (blocker is not None and
                     blocker_diag.get("confirmed", False))):
            self.release_frames = 0
            self.release_signature = None
            if side_level == LEVEL_WARNING:
                return self._make_result(
                    LEVEL_WARNING, STATE_WARNING, "warning_only",
                    "l1_side_vru_warning_only",
                    baseline, baseline, candidates, safe_pool,
                    blocker_shadow or baseline, ego_speed)
            return self._make_result(
                LEVEL_NORMAL, STATE_NORMAL, "planner",
                "l0_safe_planner_owned",
                baseline, baseline, candidates, safe_pool,
                blocker_shadow or baseline, ego_speed)

        # 6) Persistent blocker branch. It applies to stationary pedestrians,
        # slow bicycles and slow vehicles only after persistence is confirmed.
        # On an ordinary road a legal/safe bypass may be taken directly. While
        # physically inside a junction, however, a new bypass must first reach
        # a short controlled stop; normal planner turning itself is never a
        # TrustRisk lane change.
        if blocker is not None and blocker_diag.get("confirmed", False):
            in_junction = self._ego_in_junction(ego_actor)
            same_hold_actor = bool(
                hold_freshness.get("valid", False) and
                hold_freshness.get("actor_id") == blocker.actor_id)
            if in_junction and not same_hold_actor:
                stop = self._reserve_space_stop_candidate(
                    raw_path, predictions, blocker, ego_actor=ego_actor)
                self.release_frames = 0
                self.release_signature = None
                if float(ego_speed) <= self.blocker_stopped_ego_speed:
                    self._blocked_hold_actor_id = blocker.actor_id
                    self._blocked_hold_clear_frames = 0
                    self._blocked_hold_status = "junction_short_stop_complete"
                    self._blocked_hold_last_actor = blocker
                    mode = "hold"
                    reason = "junction_blocker_short_stop_complete_wait_safe_bypass"
                else:
                    mode = "controlled_stop"
                    reason = "junction_blocker_controlled_stop_before_bypass"
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, mode, reason,
                    stop, baseline, candidates, admissible,
                    blocker_shadow or stop, ego_speed)

            selected, choose_reason, shadow_lane = self._choose_blocker_candidate(
                candidates, blocker, blocker_diag, commit=True)
            if selected is not None:
                self.release_frames = 0
                self.release_signature = None
                if (not selected.path.lane_change and
                        selected.profile.kind == "stop"):
                    reserved = self._reserve_space_stop_candidate(
                        raw_path, predictions, blocker, ego_actor=ego_actor)
                    if reserved.metrics.admissible_safe:
                        selected = reserved
                if selected.path.lane_change:
                    return self._make_result(
                        LEVEL_REPLAN, STATE_REPLAN, "lane_change",
                        "persistent_blocker_l2_bypass:" + choose_reason,
                        selected, baseline, candidates, admissible,
                        shadow_lane, ego_speed)
                mode = ("hold" if selected.profile.kind == "stop" and
                        float(ego_speed) <= self.blocker_stopped_ego_speed
                        else ("controlled_stop" if selected.profile.kind == "stop"
                              else "recommended_trajectory"))
                if mode == "hold":
                    self._blocked_hold_actor_id = blocker.actor_id
                    self._blocked_hold_clear_frames = 0
                    self._blocked_hold_status = "valid"
                    self._blocked_hold_last_actor = blocker
                return self._make_result(
                    LEVEL_REPLAN, STATE_REPLAN, mode,
                    "persistent_blocker_l2_keep_until_bypass:" + choose_reason,
                    selected, baseline, candidates, admissible,
                    shadow_lane, ego_speed)

        # 7) Transient side-VRU L2 is longitudinal-only. A moving ghost VRU is
        # yielded to rather than dodged laterally.
        if side_level == LEVEL_REPLAN and side_actor is not None:
            selected, choose_reason = self._select_side_vru_l2_candidate(
                candidates, side_actor, ego_speed)
            if selected is None or worsening:
                takeover, takeover_reason = self._takeover_execution(
                    raw_path, predictions, baseline, None,
                    ego_actor=ego_actor, ego_speed=ego_speed)
                self.release_frames = 0
                self.release_signature = None
                reason = (
                    "ghost_vru_l2_deadline_l3:worsening"
                    if worsening else
                    "ghost_vru_no_l2_emergency_reserve:" + choose_reason)
                return self._make_result(
                    LEVEL_TAKEOVER, STATE_TAKEOVER, "emergency_brake",
                    reason, takeover, baseline, candidates, [], None,
                    ego_speed)
            self.release_frames = 0
            self.release_signature = None
            side_reason = str(side_diag.get("reason", "none"))
            if side_reason == "side_vru_intervention_continuity_l2":
                decision_reason = "ghost_vru_continuity_l2:" + choose_reason
            elif side_reason == "side_vru_in_corridor_l2":
                decision_reason = "ghost_vru_in_corridor_l2:" + choose_reason
            else:
                decision_reason = "ghost_vru_proactive_l2:" + choose_reason
            return self._make_result(
                LEVEL_REPLAN, STATE_REPLAN,
                "controlled_stop" if selected.profile.kind == "stop"
                else "recommended_trajectory",
                decision_reason,
                selected, baseline, candidates, admissible, selected,
                ego_speed)

        if safe_pool:
            selected, choose_reason = self._choose_safe_candidate(
                safe_pool, baseline, ego_actor)
        else:
            selected, choose_reason = None, "no_admissible_candidate"

        if selected is not None:
            self.release_frames = 0
            self.release_signature = None
            level, state, mode, reason = self._classify_level(
                selected, baseline, choose_reason)
            if (side_level == LEVEL_WARNING and selected is baseline and
                    level == LEVEL_NORMAL):
                level, state, mode = (
                    LEVEL_WARNING, STATE_WARNING, "warning_only")
                reason = "ghost_vru_side_l1_warning"
            return self._make_result(
                level, state, mode, reason, selected, baseline,
                candidates, safe_pool, blocker_shadow or selected, ego_speed)

        harm_pool = candidates
        if not self._baseline_l1_allowed(baseline):
            alternatives = [item for item in candidates if item is not baseline]
            if alternatives:
                harm_pool = alternatives
        minimum_harm = self._minimum_harm_candidate(harm_pool)
        takeover, takeover_reason = self._takeover_execution(
            raw_path, predictions, baseline, minimum_harm,
            ego_actor=ego_actor, ego_speed=ego_speed)
        self.release_frames = 0
        self.release_signature = None
        takeover_is_stop = takeover.profile.kind == "stop"
        return self._make_result(
            LEVEL_TAKEOVER, STATE_TAKEOVER,
            "emergency_brake" if takeover_is_stop else "emergency_trajectory",
            "no_admissible_candidate_l3:" + takeover_reason,
            takeover, baseline, candidates, [], minimum_harm, ego_speed)
    def _base__keep_path_candidate(self, raw_path):
        return PathCandidate(
            "keep", raw_path.copy(), side="keep", lane_change=False,
            reason="planner_reference_path")
