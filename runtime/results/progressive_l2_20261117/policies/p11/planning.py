"""Longitudinal arbitration. All supplied options have passed the native gates."""
import numpy as np

from risk_field import ClearGate


class LongitudinalPolicy:
    def __init__(self):
        self.phase = 'driving'
        self.clear = ClearGate()

    def reset(self):
        self.phase = 'driving'
        self.clear = ClearGate()

    def choose(self, now, fresh, speed, selected, scored, clear_corridors=()):
        """Return (candidate, action); None asks native arbitration for L3 braking."""
        stops = [r for r in scored if r[0].profile.kind == 'stop']
        moving = [r for r in scored if r[0].moving and r[0].command_speed >= .2]
        current = next((r for r in scored if r[0] is selected), None)

        def wait(action):
            self.phase = 'holding'
            return (stops[0][0], action) if stops else (None, 'no_safe_hold')

        def cleared(row):
            return row[2] < .18 or any(row[0] is c for c in clear_corridors)

        if self.phase in ('holding', 'restarting'):
            low_speed = [r for r in moving if cleared(r) and r[0].command_speed <= 1.0]
            if self.phase == 'holding':
                if not self.clear.update(now, fresh and bool(low_speed) and speed <= .2):
                    return wait('hold_wait')
                self.phase = 'restarting'
                self.clear = ClearGate()
                return max(low_speed, key=lambda r: r[0].command_speed)[0], 'restart'
            if not fresh or not low_speed:
                self.clear.update(now, False)
                return wait('yield_stop')
            # Three consecutive safe nominal updates while actually moving.
            if self.clear.update(now, current is not None and current[2] < .18
                                 and selected.profile.name == 'cruise' and speed >= .5):
                self.reset()
                return selected, 'handoff'
            return max(low_speed, key=lambda r: r[0].command_speed)[0], 'restart_track'

        if current is None or current[2] < .18:
            return selected, 'native_low_risk_or_guard'

        # Compare travelled metres on a common clock. Per-path progress ratios
        # make a centimetre-long, stalled planner path look as good as recovery.
        distance = {id(c): np.linalg.norm(np.diff(np.vstack([np.zeros((1, 2)),
                    c.waypoints]), axis=0), axis=1).sum() for c, _, _ in scored}
        reference = max(1., max(distance.values()))
        def cost(row):
            c, integral, _ = row
            return 3. * integral + (1. - distance[id(c)] / reference) + .2 * c.profile.comfort_cost
        best = min(scored, key=lambda r: (cost(r), r[0] is not selected))
        if cost(current) - cost(best) < .04:
            best = current
        if best[0].profile.kind == 'stop':
            if fresh and clear_corridors and speed > .2:
                # While still moving, retain a checked low-speed passage. A
                # stopped vehicle always goes through three fresh clear updates.
                return max(clear_corridors, key=lambda c: c.command_speed), 'slow_pass'
            self.clear.update(now, False)
            return wait('hold' if speed <= .15 else 'yield_stop')
        return best[0], 'ranked'
