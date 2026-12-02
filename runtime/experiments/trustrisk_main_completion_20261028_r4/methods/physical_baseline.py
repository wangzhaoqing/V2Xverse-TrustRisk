"""B_PHY control ablation: unchanged full preprocessing + keep/cruise only.
No hazard evaluation, safety arbitration, lane change or recovery. Not M0.
"""
import os
import types

class BaselineResult:
    def __init__(self, manager, candidate):
        self.level = 0
        self.state = 'B_PHY_UNCHECKED'
        self.control_mode = 'planner'
        self.reason = 'physical_keep_cruise_without_risk_arbitration'
        self.selected = candidate
        self.waypoints = manager._trustrisk_to_planner(candidate.waypoints)
        self.command_speed = float(candidate.command_speed)
        self.planner_dt = manager.planner_dt
        self.physical_execution = True
        self.lateral_authority = 'planner'
        self.brake_steer = None
    def overlay_text(self): return 'B_PHY: unchecked keep/cruise (not safety L0)'
    def log_signature(self): return self.state
    def log_text(self): return self.overlay_text()
    def to_dict(self):
        return dict(level=self.level,state=self.state,reason=self.reason,
                    command_speed=self.command_speed,waypoints=self.waypoints.tolist(),
                    safety_evaluated=False,baseline_ablation=True)

def baseline_step(self, raw_waypoints, predictions, ego_speed, timestamp=None,
                  ego_actor=None, desired_speed=None, planner_target=None,
                  planner_command=None, planner_resynced=False):
    # Original step() has already built the same curvature reference and nominal
    # speed as full. Only the risk/state-machine body is replaced here.
    self._current_timestamp = timestamp
    self._current_ego_actor = ego_actor
    self._current_ego_speed = float(ego_speed)
    raw = self._planner_to_trustrisk(self._normalize_waypoints(raw_waypoints))
    candidates = self._generate_keep_trajectory_candidates(raw)
    selected = self._baseline(candidates)
    if selected.path.name != 'keep' or selected.profile.name != 'cruise':
        raise RuntimeError('Unexpected physical baseline')
    return BaselineResult(self, selected)

def install(agent):
    if os.environ.get('TRUSTRISK_METHOD_LABEL') != 'B_PHY': return
    if getattr(agent, '_physical_baseline_installed', False): return
    if not agent.infer.trust_risk_enabled or agent.infer.trust_risk_mode != 'perception':
        raise RuntimeError('B_PHY requires perception bridge; no oracle input')
    for manager in agent.infer.trust_risk_decision:
        manager._base_step = types.MethodType(baseline_step, manager)
    agent._physical_baseline_installed = True
    print('[B_PHY] adapter=keep_cruise_only safety_evaluated=False', flush=True)
