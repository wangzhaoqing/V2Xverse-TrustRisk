"""Research arbitration before the native final physical recheck."""
from risk_field import ClearGate


class LongitudinalPolicy:
    def __init__(self):
        self.holding = False
        self.gate = ClearGate()

    def choose(self, now, fresh, speed, selected, scored):
        """scored contains only eligible options in the native safety tier."""
        if not scored:
            self.gate.update(now, False)
            return selected, 'native_no_eligible_pool'
        stops = [r for r in scored if r[0].profile.kind == 'stop']
        moving = [r for r in scored if r[0].moving and r[0].command_speed >= .2]
        if self.holding:
            clear = fresh and any(r[2] < .18 for r in moving)
            if not self.gate.update(now, clear):
                return (stops[0][0], 'hold_wait') if stops else (selected, 'native_no_checked_stop')
            # Begin with a checked lower-speed trajectory.
            self.holding = False
            return min((r for r in moving if r[2] < .18),
                       key=lambda r: r[0].command_speed)[0], 'restart'
        current = next((r for r in scored if r[0] is selected), None)
        if current is None or current[2] < .18:
            return selected, 'native_low_risk_or_guard'
        def score(row):
            c, integral, _ = row
            return 3. * integral + (1. - c.progress_ratio) + .2 * c.profile.comfort_cost
        best = min(scored, key=lambda r: (score(r), r[0] is not selected))
        if score(current) - score(best) < .04:
            best = current
        c = best[0]
        if c.profile.kind == 'stop':
            self.holding = True
            self.gate.update(now, False)
            return c, 'hold' if speed <= .15 else 'yield_stop'
        return c, 'ranked'
