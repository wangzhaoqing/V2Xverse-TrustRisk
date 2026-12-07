from __future__ import division, print_function

"""Research-facing runtime around the frozen 2026-08-14 decision core."""

try:
    from .multilevel_decision import MultiLevelDecisionManager
    from .prediction_fusion import fuse_vehicle_rsu
    from .research_contracts import DecisionOutput, PredictionSet, SceneFrame
except (ImportError, ValueError):
    from multilevel_decision import MultiLevelDecisionManager
    from prediction_fusion import fuse_vehicle_rsu
    from research_contracts import DecisionOutput, PredictionSet, SceneFrame


SOURCE_ORACLE_GROUND_TRUTH = "oracle_ground_truth"
SOURCE_KINEMATIC_BASELINE = "kinematic_baseline"
SOURCE_VEHICLE = "vehicle"
SOURCE_RSU = "rsu"
SOURCE_FUSED_BASELINE = "fused_baseline"


class TrustRiskResearchRuntime(object):
    """Selects an explicit prediction source and invokes the legacy public API.

    The important distinction is that ``oracle_ground_truth`` preserves the
    provided future path.  It does not enable the frozen core's CARLA-current-
    velocity replacement, which is now named ``kinematic_baseline`` here.
    """

    def __init__(self, prediction_source=SOURCE_ORACLE_GROUND_TRUTH,
                 decision_config=None, vehicle_reliability=1.0,
                 rsu_reliability=1.0):
        self.prediction_source = str(prediction_source)
        supported = {
            SOURCE_ORACLE_GROUND_TRUTH,
            SOURCE_KINEMATIC_BASELINE,
            SOURCE_VEHICLE,
            SOURCE_RSU,
            SOURCE_FUSED_BASELINE,
        }
        if self.prediction_source not in supported:
            raise ValueError("unsupported prediction source: {}".format(
                self.prediction_source))
        config = dict(decision_config or {})
        if self.prediction_source == SOURCE_KINEMATIC_BASELINE:
            selected_runtime_mode = "oracle"
            selected_kinematic_override = True
        else:
            selected_runtime_mode = "provided_future"
            selected_kinematic_override = False
        # prediction_source is an explicit research choice, so it must not be
        # weakened by a stale decision_config value.
        config["mode"] = selected_runtime_mode
        config["oracle_use_carla_kinematics"] = int(
            selected_kinematic_override)
        # Offline replay must not inherit the Linux-only /tmp debug path. Live
        # CARLA callers can explicitly enable automatic dumps in their config.
        config.setdefault("debug_auto_dump", 0)
        self.manager = MultiLevelDecisionManager(config)
        # The frozen compatibility core intentionally gives legacy TRUSTRISK_*
        # environment variables precedence over config. That is appropriate for
        # old CARLA launch scripts, but wrong for this explicit research-source
        # boundary: a stale TRUSTRISK_MODE=oracle would silently turn recorded
        # future truth back into constant-velocity extrapolation. Re-assert only
        # these source-semantics fields after construction; all policy thresholds
        # retain their legacy environment behaviour.
        self.manager.runtime_mode = selected_runtime_mode
        self.manager.oracle_use_carla_kinematics = bool(
            selected_kinematic_override)
        self.manager.debug_auto_dump = bool(config.get("debug_auto_dump", 0))
        self.vehicle_reliability = float(vehicle_reliability)
        self.rsu_reliability = float(rsu_reliability)

    def _select_predictions(self, frame):
        trust_estimates = []
        if self.prediction_source == SOURCE_FUSED_BASELINE:
            selected, trust_estimates = fuse_vehicle_rsu(
                frame.prediction_set(SOURCE_VEHICLE),
                frame.prediction_set(SOURCE_RSU),
                vehicle_reliability=self.vehicle_reliability,
                rsu_reliability=self.rsu_reliability,
            )
            return selected, trust_estimates

        lookup = self.prediction_source
        if lookup == SOURCE_KINEMATIC_BASELINE:
            # The seed tensor supplies actor identity and horizon; with a live
            # ego_actor the frozen core replaces it using current CARLA velocity.
            lookup = SOURCE_KINEMATIC_BASELINE
        selected = frame.prediction_set(lookup)
        if selected is None:
            raise ValueError(
                "frame at {} has no prediction set '{}'".format(
                    frame.timestamp, lookup))
        return selected, trust_estimates

    def step(self, frame, ego_actor=None):
        if not isinstance(frame, SceneFrame):
            frame = SceneFrame.from_dict(frame)
        selected, trust_estimates = self._select_predictions(frame)
        result = self.manager.step(
            frame.raw_waypoints,
            selected.predictions,
            ego_speed=frame.ego_speed,
            timestamp=frame.timestamp,
            ego_actor=ego_actor,
            desired_speed=frame.desired_speed,
        )
        return DecisionOutput.from_legacy(
            result,
            prediction_source=selected.source,
            trust_estimates=trust_estimates,
        )
