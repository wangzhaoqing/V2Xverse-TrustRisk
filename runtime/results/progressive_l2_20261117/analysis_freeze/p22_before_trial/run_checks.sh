#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
python -m unittest -q \
  test_decision test_campaign test_anticipation test_progress test_sweep \
  test_field_analysis test_field_plan test_waiting_variant test_observed_surface test_prefix_observation_staging test_command_postprocess_staging \
  test_progressive_contact test_progressive_lattice test_progressive_audit \
  test_progressive_backup test_progressive_session test_progressive_tracking \
  test_progressive_corridor test_progressive_route_corridor test_progressive_execution_control test_progressive_navigation test_progressive_public_map_reference test_progressive_handoff \
  test_progressive_execution_prefix test_progressive_prefix_contact test_progressive_control_preview \
  test_progressive_road_horizon test_progressive_junction_road test_progressive_driving_surface test_progressive_field \
  l2_field.test_field l2_field.test_bypass l2_field.test_stationary \
  l2_field.test_risk_planner l2_field.test_corridor l2_field.test_handoff \
  bev.test_risk_layer
python -m unittest discover -s ../../results/progressive_l2_20261117 -p test_report_trials.py -q
