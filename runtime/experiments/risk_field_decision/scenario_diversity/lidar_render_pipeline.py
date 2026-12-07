"""Disable display-only RSU cameras in the LiDAR-only evaluation pipeline."""
import ast
import inspect
import textwrap


def install():
    from leaderboard.sensors.fixed_sensors import RoadSideUnit
    original_sensors = RoadSideUnit.sensors
    original_process = RoadSideUnit.process

    def lidar_sensors(self, *args, **kwargs):
        return [s for s in original_sensors(self, *args, **kwargs)
                if not s['type'].startswith('sensor.camera.')]

    # The original process keeps the LiDAR and calibration code exactly.
    # RGB is display-only (FAST_EVAL already disables the ego RGB inputs).
    # Represent disabled display images as None, never synthetic sensor data.
    tree = ast.parse(textwrap.dedent(inspect.getsource(original_process)))
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'pos']
    if len(loops) != 1:
        raise RuntimeError('Unexpected RSU display image loop')
    loops[0].body = ast.parse('results["rgb_" + pos] = None').body
    ast.fix_missing_locations(tree)
    namespace = dict(original_process.__globals__)
    exec(compile(tree, '<lidar_only_RSU_display_disabled>', 'exec'), namespace)
    RoadSideUnit.process = namespace['process']
    RoadSideUnit.sensors = lidar_sensors
