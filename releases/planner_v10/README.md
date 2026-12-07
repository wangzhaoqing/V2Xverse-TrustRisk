# Frozen planner V10 — 2026-12-07

V10 is the current frozen planner selected by the project owner. This is a research progress snapshot, not a claim of collision-free deployment readiness.

For integration with a partner's cooperative perception and prediction stack, read the [Chinese integration guide](../../docs/integration_v10/README.md) and [Codex task](../../docs/integration_v10/CODEX_TASK.md). The supplementary [expanded source reference](integration_reference/README.md) preserves actual V10 staged files; it is not a standalone SDK. The frozen policy hashes remain unchanged.

## Method

Risk-active planning uses a forward SE(2) spatial guide (position and heading, approximately 28m) and control-consistent multimodal MPPI. The spatial guide supports bypass and return to the public route; actual steering and longitudinal commands are rolled out together. Reference availability is independent of current lateral/heading alignment. The original published destination bounds the search goal, and terminal speed uses 2D endpoint distance. Road deviation enters a continuous cost; observed-body contact remains checked. L0 retains V8 nominal MPPI without risk-field costs. Dynamic forecast support remains 2 seconds, navigation cost 3 seconds. This is a project adaptation, not an exact published-method reproduction.

## Results (21 conditions per method)

|Method|Zero-collision arrivals|Collision conditions|Blocked|Timed out|
|---|---:|---:|---:|---:|
|V8|14/21|2|4|1|
|V9|16/21|0|5|0|
|V10|18/21|1|2|0|

Arrival includes the shared endpoint tolerance (at least98%, within1.5m, settled1s); it does not imply all traffic rules or interaction-closure criteria passed. Retest/selection history, where present, must not be represented as a clean first-attempt comparison. See exported raw terminal records under evidence/.

On the11 conditions all three methods reached without collision, mean stopped time is9.97/9.05/9.05seconds (V8/V9/V10); median of per-case planning medians is218.71/265.17/205.93ms. Online timing depends on trajectory and system load; this is not a same-input speed benchmark. These21 scenarios are a development suite, not an unseen generalization set.

V10 remaining failures: forced cut-in blocked at61.30%; illegal junction intrusion blocked at48.37%; no-signal junction route bicycle collision at89.83%. V9 remains the zero-collision baseline; V10 has higher arrival coverage but is not uniformly superior.

## Contents and reproducibility limits

- policy/: exact frozen planner modules; FREEZE.json contains SHA256 for every module.
- fixture_policy/: shared scenario fixture revision.
- plan.json: fixed21 scenario definitions; scenario assets and runner sources are under runtime/experiments/risk_field_decision/scenario_diversity/.
- evidence/: compact V8/V9/V10 terminal records, identities and video quality receipts.
- verify_freeze.py: verify frozen policy hashes without CARLA.

The local native integration uses CARLA, project model checkpoints, a Python3.7 environment and historical staging templates. Some adapter/config paths still refer to the original workstation and historical results. This upload preserves source and evaluation evidence but is **not yet a self-contained one-command reproduction**. CARLA binaries, model weights, datasets, MP4s, raw point clouds, private credentials and internal presentation files are not uploaded. Video quality receipts refer to locally retained videos and do not provide downloadable videos.

Upstream V2XVerse copyright/license and attribution remain in the repository. The original project documentation remains below the release link in the root README.
