import numpy as np
from collections import deque
from team_code.render_v2x import render, render_self_car

class PIDController(object):
    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, n=20):
        self._K_P = K_P
        self._K_I = K_I
        self._K_D = K_D

        self._window = deque([0 for _ in range(n)], maxlen=n)
        self._max = 0.0
        self._min = 0.0

    def step(self, error):
        self._window.append(error)
        self._max = max(self._max, abs(error))
        self._min = -abs(self._max)

        if len(self._window) >= 2:
            integral = np.mean(self._window)
            derivative = self._window[-1] - self._window[-2]
        else:
            integral = 0.0
            derivative = 0.0

        return self._K_P * error + self._K_I * integral + self._K_D * derivative

    def preview(self, error):
        values = list(self._window)
        values.append(error)
        values = values[-self._window.maxlen:]
        integral = np.mean(values)
        derivative = values[-1]-values[-2] if len(values)>1 else 0.
        return self._K_P*error + self._K_I*integral + self._K_D*derivative

def downsample_waypoints(waypoints, precision=0.2):
    """
    waypoints: [float lits], 10 * 2, m
    """
    downsampled_waypoints = []
    downsampled_waypoints.append(np.array([0, 0]))
    last_waypoint = np.array([0.0, 0.0])
    for i in range(10):
        now_waypoint = waypoints[i]
        dis = np.linalg.norm(now_waypoint - last_waypoint)
        if dis > precision:
            interval = int(dis / precision)
            move_vector = (now_waypoint - last_waypoint) / (interval + 1)
            for j in range(interval):
                downsampled_waypoints.append(last_waypoint + move_vector * (j + 1))
        downsampled_waypoints.append(now_waypoint)
        last_waypoint = now_waypoint
    return downsampled_waypoints

def collision_detections(map1, map2, threshold=0.04):
    """
    map1: rendered surround vehicles
    map2: self-car
    """
    assert map1.shape == map2.shape
    overlap_map = (map1 > 0.01) & (map2 > 0.01)
    ratio = float(np.sum(overlap_map)) / np.sum(map2 > 0)
    ratio2 = float(np.sum(overlap_map)) / np.sum(map1 > 0)
    if ratio < threshold:
        return True
    else:
        return False

def get_max_safe_distance(meta_data, downsampled_waypoints, t, collision_buffer, threshold):
    surround_map = render(meta_data.reshape(20, 20, 7), t=t)[0][:100, 40:140]
    if np.sum(surround_map) < 1:
        return np.linalg.norm(downsampled_waypoints[-3])
    hero_bounding_box = np.array([2.45, 1.0]) + collision_buffer
    safe_distance = 0.0
    for i in range(len(downsampled_waypoints) - 2):
        aim = (downsampled_waypoints[i + 1] + downsampled_waypoints[i + 2]) / 2.0
        loc = downsampled_waypoints[i]
        ori = aim - loc
        self_car_map = render_self_car(loc=loc, ori=ori, box=hero_bounding_box)[
            :100, 40:140
        ]
        if collision_detections(surround_map, self_car_map, threshold) is False:
            break
        safe_distance = max(safe_distance, np.linalg.norm(loc))
    return safe_distance

class V2X_Controller(object):
    def __init__(self, config):
        self.turn_controller = PIDController(
            K_P=config['turn_KP'],
            K_I=config['turn_KI'],
            K_D=config['turn_KD'],
            n=config['turn_n']
        )
        self.speed_controller = PIDController(
            K_P=config['speed_KP'],
            K_I=config['speed_KI'],
            K_D=config['speed_KD'],
            n=config['speed_n'],
        )
        self.collision_buffer = np.array(config['collision_buffer'])
        self.config = config
        self.detect_threshold = config['detect_threshold']
        self.stop_steps = 0
        self.forced_forward_steps = 0

        self.red_light_steps = 0
        self.block_red_light = 0

        self.block_stop_sign_distance = 0
        self.stop_sign_trigger_times = 0

    @staticmethod
    def _v2xverse_heading_error(point):
        """Steering error for V2Xverse native [right, -forward] coordinates.

        This intentionally uses the same angle convention as the original
        target-point controller, so TrustRisk lane trajectories do not invent
        a second steering sign convention.
        """
        point = np.asarray(point, dtype=np.float32).reshape(-1)
        if point.size < 2:
            return 0.0
        theta = np.arctan2(float(point[0]), float(point[1]) + 1e-7)
        return float(np.sign(theta) * (180.0 - abs(np.degrees(theta))) / 90.0)

    def _trajectory_aim_point(self, waypoints):
        """Choose a stable look-ahead point from selected TrustRisk waypoints."""
        if waypoints.ndim != 2 or waypoints.shape[0] == 0:
            return np.zeros(2, dtype=np.float32)
        lookahead = float(self.config.get('trustrisk_waypoint_lookahead', 3.0))
        norms = np.linalg.norm(waypoints[:, :2], axis=1)
        valid = np.where(norms >= lookahead)[0]
        index = int(valid[0]) if valid.size else int(np.argmax(norms))
        return np.asarray(waypoints[index, :2], dtype=np.float32)

    def preview_nominal(self, target, speed, ego_actor):
        """Preview the SAME target PID without consuming its history.

        Use ego physics (not actor ground truth) to estimate its swept path.
        The estimate is a steering envelope, not a CARLA dynamics guarantee.
        """
        angle = self._v2xverse_heading_error(target) if speed >= .01 else 0.
        steer = float(np.clip(self.turn_controller.preview(angle), -1., 1.))
        if not hasattr(self, '_ego_steering_physics'):
            physics = ego_actor.get_physics_control()
            wheels = physics.wheels
            if len(wheels) != 4:
                raise ValueError('four-wheel ego required for steering preview')
            positions = np.array([[w.position.x,w.position.y,w.position.z] for w in wheels])
            wheelbase = float(np.linalg.norm(positions[:2].mean(0)-positions[2:].mean(0)))*.01
            maximum = max(w.max_steer_angle for w in wheels)
            if wheelbase < 1. or maximum <= 0.:
                raise ValueError('invalid ego steering geometry')
            self._ego_steering_physics = (wheelbase, np.radians(maximum),
                [(p.x,p.y) for p in physics.steering_curve])
        wheelbase, maximum, curve = self._ego_steering_physics
        # CARLA/Unreal steering curve is keyed by forward speed in km/h.
        curve = sorted(curve)
        scale = float(np.interp(max(0.,speed)*3.6, [p[0] for p in curve],
                                [p[1] for p in curve])) if curve else 1.
        curvature = float(np.tan(steer*maximum*scale)/wheelbase)
        return steer, curvature

    def run_step(self, route_info):
        """
        route_info: {
            'speed': float, m/s,
            'waypoints': [float list], 10 * 2, V2Xverse native [right,-forward],
            'target': original V2Xverse target point,
            'trust_risk_active': bool,
            'trust_risk_waypoint_steer': bool,
        }
        """
        speed = float(np.asarray(route_info['speed']).reshape(-1)[0])
        waypoints = np.array(route_info['waypoints'])
        trust_risk_active = bool(route_info.get('trust_risk_active', False))
        trust_risk_enabled = bool(route_info.get('trust_risk_enabled', False))
        physical_execution = bool(route_info.get('trust_risk_physical_execution', False))
        trust_risk_waypoint_steer = bool(
            route_info.get('trust_risk_waypoint_steer', False))

        # Preserve original deadlock recovery only outside TrustRisk L2/L3.
        # During TrustRisk intervention, a forced-forward pulse would conflict
        # with the risk controller and is therefore disabled and cleared.
        if trust_risk_active or trust_risk_enabled:
            self.stop_steps = 0
            self.forced_forward_steps = 0
        elif speed < 0.2:
            self.stop_steps += 1
        else:
            self.stop_steps = max(0, self.stop_steps - 10)

        aim = route_info['target']
        angle_tg = self._v2xverse_heading_error(aim)

        # L0/L1/keep retains the original target-point steering exactly.
        # Only an actually selected TrustRisk lane-change trajectory receives
        # lateral execution authority.
        if trust_risk_waypoint_steer:
            aim_wp = self._trajectory_aim_point(waypoints)
            angle = self._v2xverse_heading_error(aim_wp)
        else:
            angle = angle_tg

        if speed < 0.01 and not trust_risk_waypoint_steer:
            angle = 0
        steer = self.turn_controller.step(angle)
        steer = np.clip(steer, -1.0, 1.0)
        if physical_execution and 'trust_risk_brake_steer' in route_info:
            steer = float(route_info['trust_risk_brake_steer'])

        brake = False
        displacement = np.linalg.norm(waypoints, ord=2, axis=1)
        desired_speed = np.mean(np.diff(displacement)[:3]) * 5 * self.config['max_speed'] / 5
        if physical_execution:
            desired_speed = float(route_info['trust_risk_command_speed'])
            desired_speed = float(np.clip(desired_speed, 0., self.config['max_speed']))
            if not np.isfinite(desired_speed):
                raise ValueError('non-finite TrustRisk command speed')

        delta = np.clip(desired_speed - speed, 0.0, self.config['clip_delta'])
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.config['max_throttle'])

        if speed > desired_speed * self.config['brake_ratio']:
            brake = True
        if physical_execution and desired_speed < self.config.get('brake_speed', .1):
            brake = True
            throttle = 0.0
        if physical_execution and brake:
            throttle = 0.0
            # Positive integral accumulated before an L3 stop must not create
            # a surge when L3 hands back to following/normal driving.
            self.speed_controller._window.clear()
            self.speed_controller._window.extend([0.] * self.speed_controller._window.maxlen)

        if not trust_risk_active and not trust_risk_enabled:
            if self.stop_steps > 100:
                self.forced_forward_steps = 12
                self.stop_steps = 0
            if self.forced_forward_steps > 0:
                throttle = 0.8
                brake = False
                self.forced_forward_steps -= 1

        meta_info_1 = "speed: %.2f, target_speed: %.2f, angle: %.2f, [%.2f, %.2f, %.2f, %.2f, %.2f]" % (
            speed,
            desired_speed, angle,
            self.turn_controller._window[0], self.turn_controller._window[1],
            self.turn_controller._window[2], self.turn_controller._window[3],
            self.turn_controller._window[4]
        )
        meta_info_2 = "stop_steps:%d" % (self.stop_steps)
        meta_info = {
            1: meta_info_1,
            2: meta_info_2,
        }

        return steer, throttle, brake, meta_info
