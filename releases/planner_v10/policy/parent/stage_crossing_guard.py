"""Install the confirmed-crossing guard only onto a staged instrumented trial."""
from pathlib import Path
import shutil


def stage(folder):
    package = Path(folder)/'l2_field'
    planner = package/'risk_planner.py'
    source = planner.read_text()
    changes = [('from .occlusion_guard import OcclusionGuard','from .occlusion_release_guard import ConfirmedCrossingGuard, measured_coverage'),
               ('self._occlusion_guard = OcclusionGuard()','self._occlusion_guard = ConfirmedCrossingGuard()'),
               ('field.tracks, manager._current_ego_speed, manager._ego_extent(), manager._current_timestamp)\n            if stop:',
                '''field.tracks, manager._current_ego_speed, manager._ego_extent(), manager._current_timestamp,
                self.streams.origin, self.streams.yaw, coverage=lambda p: measured_coverage(
                    p, self.agent, self.lidar_packets, actor, data['low_lidar']['ground_fit']))
            if self._occlusion_guard.last_release:
                data['crossing_guard_release'] = self._occlusion_guard.last_release
            if stop:''')]
    for old,new in changes:
        if source.count(old)!=1:
            raise ValueError('Unexpected prior occlusion guard in staged planner')
        source = source.replace(old,new)
    anchor = "            if not hasattr(self, '_occlusion_guard'):\n                from .occlusion_release_guard import ConfirmedCrossingGuard, measured_coverage"
    if source.count(anchor)!=1:
        raise ValueError('Missing staged crossing guard import')
    source = source.replace(anchor, "            from .occlusion_release_guard import ConfirmedCrossingGuard, measured_coverage\n            if not hasattr(self, '_occlusion_guard'):")
    compile(source,str(planner),'exec')
    shutil.copyfile(str(Path(__file__).with_name('occlusion_release_guard.py')),str(package/'occlusion_release_guard.py'))
    planner.write_text(source)
