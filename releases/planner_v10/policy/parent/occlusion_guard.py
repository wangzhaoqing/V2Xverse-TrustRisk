"""Preserve a native emergency stop when a vehicle screens a reachable pedestrian.

All online geometry is supplied by ego/RSU perception in local right/forward
coordinates. The rule is a veto on a moving field override, not a planner or
an inferred occupancy grid. It cannot certify the absence of static debris.
"""
import math
from pathlib import Path
import shutil


def screens_pedestrian(vehicle, pedestrian_xy):
    """Intersect the ray from the ego origin to the pedestrian with a car OBB."""
    x, y = vehicle['xy'][0]
    dx, dy = pedestrian_xy
    length, width = vehicle['extent']
    yaw = vehicle['yaw']
    sin_yaw, cos_yaw = math.sin(yaw), math.cos(yaw)
    # Clip the view segment in the vehicle's forward / right axes.
    enter, leave = 0., 1.
    for ax, ay, half in ((sin_yaw, cos_yaw, length), (cos_yaw, -sin_yaw, width)):
        center = ax*x + ay*y
        ray = ax*dx + ay*dy
        if abs(ray) < 1e-9:
            if abs(center) > half:
                return False
            continue
        a, b = sorted(((center-half)/ray, (center+half)/ray))
        enter, leave = max(enter, a), min(leave, b)
        if leave <= enter:
            return False
    return leave > 0. and enter < 1.


class OcclusionGuard:
    def __init__(self):
        self.last_screened = -math.inf
        self.last_time = -math.inf

    def evaluate(self, level, native_speed, reason, tracks, ego_speed, extent, now):
        if now < self.last_time:
            self.last_screened = -math.inf
        self.last_time = now
        if level != 3 or native_speed > .01:
            self.last_screened = -math.inf
            return None
        if 'ghost_vru_direct_l3' in reason or 'ghost_vru_l2_deadline_l3' in reason:
            return dict(reason='native_vru_emergency', native_reason=reason)
        # Observe a 3 s potential crossing window, with lateral pedestrian
        # reach of 3 m/s. Only a native emergency stop can engage this veto.
        length, width = extent
        forward_limit = length + 3.*max(ego_speed, 0.)
        vehicles = [track for track in tracks if track['label'] == 0]
        for track in tracks:
            if track['label'] != 1:
                continue
            xy = track['xy'][0]
            if not (0. < xy[1] <= forward_limit and abs(xy[0]) <= width+9.):
                continue
            for vehicle in vehicles:
                if screens_pedestrian(vehicle, xy):
                    self.last_screened = now
                    return dict(reason='screened_reachable_pedestrian',
                                pedestrian=[track['source'], track['id']],
                                occluder=[vehicle['source'], vehicle['id']])
        if now-self.last_screened <= .6:
            return dict(reason='brief_track_dropout_during_native_emergency',
                        last_screened_s=self.last_screened)
        return None


def stage(folder):
    """Install into a fresh staged trial, never the frozen source policy."""
    package = Path(folder)/'l2_field'
    planner = package/'risk_planner.py'
    src = planner.read_text()
    target = "            data['emergency_candidate']=self.braking_certificate(field,actor)\n"
    if src.count(target) != 1:
        raise ValueError('Unexpected risk planner brake arbitration anchor')
    change = """            if not hasattr(self, '_occlusion_guard'):
                from .occlusion_guard import OcclusionGuard
                self._occlusion_guard = OcclusionGuard()
            stop = self._occlusion_guard.evaluate(level, selected.command_speed, reason,
                field.tracks, manager._current_ego_speed, manager._ego_extent(), manager._current_timestamp)
            if stop:
                data.update(gate='field_emergency', native_emergency_veto=stop)
                return None
"""
    if 'native_emergency_veto=stop' in src:
        raise ValueError('Guard already staged')
    src = src.replace(target, target+change)
    compile(src, str(planner), 'exec')
    shutil.copyfile(str(Path(__file__)), str(package/'occlusion_guard.py'))
    planner.write_text(src)
