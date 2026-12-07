"""Install frozen components onto the ordinary per-trial copy of P26."""
from importlib import util
from pathlib import Path


def stage(folder):
    policy = Path(__file__).resolve().parent
    for name in ('stage_grade', 'low_obstacle_field', 'occlusion_guard', 'stage_projection',
                 'stage_center', 'exact_surface_grid', 'ranking_field_batch', 'stage_crossing_guard', 'stage_flat_grade', 'curve_fallback', 'stage_recovery', 'stage_continuation', 'scalar_sat', 'stage_connector_samples', 'complete_curve_search', 'execution_intent', 'global_motion_search', 'endpoint_sampling', 'stage_support', 'tracklet_support', 'sensor_evidence'):
        spec = util.spec_from_file_location('candidate_' + name, str(policy/(name+'.py')))
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.stage(folder)

    import shutil
    for name in ("level_persistence.py","interaction_episode.py","safe_wait.py","level_evidence.py"):
        shutil.copyfile(str(policy/name),str(Path(folder)/name))
