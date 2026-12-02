"""Pure Python calibration primitives. Never imported by the driving agent."""
import math


def local_xy(point, origin):
    a = math.radians(origin['yaw'])
    dx, dy = point['x'] - origin['x'], point['y'] - origin['y']
    return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)


def world_xy(s, l, origin, dz=0.0):
    a = math.radians(origin['yaw'])
    return dict(x=origin['x'] + s * math.cos(a) - l * math.sin(a),
                y=origin['y'] + s * math.sin(a) + l * math.cos(a),
                z=origin['z'] + dz, yaw=origin['yaw'])


def corners(state):
    """World OBB corners; bbox centre/rotation must already be composed."""
    a = math.radians(state['yaw'])
    return [(state['x'] + u * math.cos(a) - v * math.sin(a),
             state['y'] + u * math.sin(a) + v * math.cos(a))
            for u, v in [(-state['ex'], -state['ey']), (state['ex'], -state['ey']),
                         (state['ex'], state['ey']), (-state['ex'], state['ey'])]]


def overlap(a, b):
    if abs(a['z'] - b['z']) > a['ez'] + b['ez']:
        return False
    pa, pb = corners(a), corners(b)
    for poly in (pa, pb):
        for p, q in zip(poly, poly[1:] + poly[:1]):
            axis = (-(q[1] - p[1]), q[0] - p[0])
            da = [x * axis[0] + y * axis[1] for x, y in pa]
            db = [x * axis[0] + y * axis[1] for x, y in pb]
            if max(da) < min(db) or max(db) < min(da):
                return False
    return True


def path_control(position, points, index, speed, tolerance=0.15):
    """Advance only through observed waypoints; never teleport."""
    while index < len(points):
        p = points[index]
        dx, dy = p['x'] - position['x'], p['y'] - position['y']
        distance = math.hypot(dx, dy)
        if distance > tolerance:
            return index, dx / distance, dy / distance, speed
        index += 1
    return index, 0.0, 0.0, 0.0


class Trigger:
    def __init__(self, distance, delay=0.0):
        if distance <= 0 or delay < 0:
            raise ValueError('distance must be positive and delay nonnegative')
        self.distance, self.delay, self.time = distance, delay, None

    def update(self, front_s, now):
        if self.time is None and front_s >= -self.distance:
            self.time = now
        return self.time is not None and now >= self.time + self.delay


def summarize(rows, events, mode, path_count, dt=0.05):
    """Diagnostics, NOT an automatic G0/G1 pass or official scoring."""
    by_frame = {r['frame']: r for r in rows}
    missing = [e['frame'] for e in events if e['frame'] not in by_frame]
    gaps = [b['frame'] - a['frame'] for a, b in zip(rows, rows[1:])
            if b['frame'] != a['frame'] + 1 or abs(b['t'] - a['t'] - dt) > 0.001]
    matched_events = []
    for e in events:
        item = dict(e)
        snap = by_frame.get(e['frame'])
        item['ego_speed_same_frame'] = snap['ego']['speed'] if snap and snap.get('ego') else None
        role = e.get('monitored_role', 'ego')
        item['monitored_speed_same_frame'] = snap[role]['speed'] if snap and snap.get(role) else None
        matched_events.append(item)
    target_rows = [r for r in rows if r.get('target')]
    motion = sum(math.hypot(b['target']['x'] - a['target']['x'],
                           b['target']['y'] - a['target']['y'])
                 for a, b in zip(target_rows, target_rows[1:]))
    completed = any(r.get('path_index', 0) >= path_count for r in rows) if path_count else None
    brake_rows = [r for r in rows if r.get('brake_command')]
    stop = None
    for i, r in enumerate(brake_rows):
        window = brake_rows[i:i + 10]
        if len(window) == 10 and all(x['ego']['speed'] < 0.1 for x in window):
            stop = r
            break
    start = brake_rows[0] if brake_rows else None
    decel = next((r for r in brake_rows if start and r['ego']['speed'] < start.get('command_ego_speed', start['ego']['speed']) - 0.2), None)
    return dict(status='EVIDENCE_INCOMPLETE', automatic_G0_G1_pass=False,
                mode=mode, frames=len(rows), frame_or_time_gaps=gaps,
                collision_callbacks=matched_events, unmatched_collision_frames=missing,
                sampled_obb_overlap_frames=[r['frame'] for r in rows if r.get('obb_overlap')],
                target_path_completed=completed, target_distance_m=motion,
                stop_distance_m=(stop['ego_s'] - start.get('command_ego_s', start['ego_s'])) if stop and start else None,
                brake_onset_delay_s=(decel['t'] - start.get('command_time', start['t'])) if decel and start else None,
                brake_speed_mps=start.get('command_ego_speed', start['ego']['speed']) if start else None,
                limitations=['Sampled 20Hz OBB overlap is not continuous swept collision proof.',
                             'Geometry, actual input visibility, source timing and legal-action review still required.',
                             'Diagnostic collision sensor events are not leaderboard official scores.'])
