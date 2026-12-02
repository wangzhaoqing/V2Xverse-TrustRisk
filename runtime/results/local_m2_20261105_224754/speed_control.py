"""Calibration-only PI speed servo; never a driving-method baseline."""
class SpeedController:
    revision = 'r5_pi_antiwindup'

    def __init__(self):
        self.integral = 0.0

    def update(self, target, measured, dt=0.05, braking=False):
        error = target - measured
        if braking:
            self.integral = 0.0
            return 0.0, 1.0
        candidate = self.integral + 0.20 * error * dt
        raw = 0.35 * error + candidate
        # Integrate within actuator bounds or when unwinding saturation.
        if (0.0 <= raw <= 0.7) or (raw > 0.7 and error < 0) or (raw < 0 and error > 0):
            self.integral = max(0.0, min(0.7, candidate))
        throttle = max(0.0, min(0.7, 0.35 * error + self.integral))
        brake = 0.0
        if error < -0.3:
            throttle = 0.0
            brake = min(0.3, -error * 0.25)
        return throttle, brake
