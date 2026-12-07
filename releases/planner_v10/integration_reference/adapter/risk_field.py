"""Time-aligned world-frame uploads and a sparse, ego-frame occupancy field."""
from dataclasses import dataclass
import math

import numpy as np

TTL = 0.65  # seconds since last detection, including network age


@dataclass(frozen=True)
class Upload:
    source: str
    track: int
    label: int
    stamp: float  # capture time; xy already predicted to capture time by tracker
    age: float    # time from last actual observation to capture
    xy: tuple
    velocity: tuple
    confidence: float
    # Optional measured half-length, half-width and world heading (radians).
    box: tuple = ()
    hits: int = 1
    velocity_momentum: float = .65


def axes(yaw):
    return np.array([[-math.sin(yaw), math.cos(yaw)],
                     [math.cos(yaw), math.sin(yaw)]])


def segment_hits(start, end, lower, upper):
    """Slab intersection, including targets entering the ROI between samples."""
    first, last = 0., 1.
    for a, b, lo, hi in zip(start, end, lower, upper):
        if abs(b - a) < 1e-9:
            if not lo <= a <= hi:
                return False
        else:
            before, after = sorted(((lo - a) / (b - a), (hi - a) / (b - a)))
            first, last = max(first, before), min(last, after)
    return first <= last


class RiskCloud:
    def __init__(self, uploads):
        self.uploads = uploads

    def for_ego(self, now, origin, yaw, paths, horizon, braking_distance):
        basis = axes(yaw)
        points = np.vstack([np.zeros((1, 2))] + list(paths))
        lower, upper = points.min(axis=0), points.max(axis=0)
        upper[1] = max(upper[1], braking_distance)
        modes = []
        for u in self.uploads:
            values = [u.stamp, u.age, *u.xy, *u.velocity, u.confidence]
            lag = now - u.stamp
            age = u.age + max(lag, 0.)
            if (not np.isfinite(values).all() or lag < -1e-6 or u.age < 0
                    or age > TTL or not 0 <= u.confidence <= 1):
                continue
            velocity = np.asarray(u.velocity).dot(basis)
            pos = (np.asarray(u.xy) - origin).dot(basis) + velocity * max(lag, 0.)
            # Circumscribed target disc; model uncertainty grows with age and horizon.
            radius = {0: 2.7, 1: .55, 3: 1.25}.get(u.label, 2.7)
            if u.box:
                if len(u.box) != 3 or not np.isfinite(u.box).all() or min(u.box[:2]) <= 0.:
                    continue
                radius = math.hypot(*u.box[:2])
            sigma = .35 + .8 * (1. - u.confidence) + age
            pad = 3. + radius + 3. * (sigma + .25 * horizon)
            from l2_field.prediction_support import roi_motion
            support_start,support_end,support_pad = roi_motion(pos,velocity,pad,
                u.box[2]-yaw if u.box else 0.,u.label,u.hits,u.velocity_momentum,age,horizon)
            if segment_hits(support_start,support_end,lower-support_pad,upper+support_pad):
                modes.append(dict(source=u.source, track=u.track, label=u.label,
                                  xy=pos.tolist(), velocity=velocity.tolist(),
                                  confidence=u.confidence, age=age, sigma=sigma, hits=u.hits, velocity_momentum=u.velocity_momentum,
                                  growth=.25, corroborated_stationary=False,
                                  radius=radius, box=list(u.box[:2]),
                                  heading=u.box[2]-yaw if u.box else 0.))
        # One-to-one class-and-distance association at a common instant. Keep both
        # velocity hypotheses even for a matched identity; averaging can erase a crossing.
        edges = []
        for i, a in enumerate(modes):
            for j in range(i):
                b = modes[j]
                if a['source'] != b['source'] and a['label'] == b['label']:
                    distance = np.linalg.norm(np.subtract(a['xy'], b['xy']))
                    if distance <= 2.5:
                        edges.append((distance, i, j))
        matched = set()
        for _, i, j in sorted(edges):
            if i not in matched and j not in matched:
                key = sorted((modes[n]['source'] + '/' + str(modes[n]['track']) for n in (i, j)))
                for n in (i, j):
                    modes[n]['object'] = '+'.join(key)
                # Use repeated, time-aligned agreement to estimate uncertainty
                # for a stationary vehicle. Both measured boxes and both future
                # centers remain in the field. Crossing or unconfirmed modes
                # keep their independent widening uncertainty envelopes.
                a, b = modes[i], modes[j]
                delta = float(np.linalg.norm(np.subtract(a['xy'], b['xy'])))
                speeds = [float(np.linalg.norm(m['velocity'])) for m in (a,b)]
                fresh, older = sorted((a,b), key=lambda m: m['age'])
                corroborated = (a['label'] == 0 and min(a['hits'], b['hits']) >= 3
                                and bool(a['box'] and b['box'])
                                and min(a['confidence'], b['confidence']) >= .70
                                and fresh['age'] < .05 and older['age'] <= .45
                                and delta < .6 and max(speeds) < .30)
                if corroborated:
                    # Sensor precision plus measured between-source spread (m).
                    # The velocity bound retains future growth even at rest.
                    precision = .35 + .8 * (1. - min(a['confidence'], b['confidence']))
                    sigma = math.hypot(precision, .5*delta)
                    for m in (a,b):
                        m.update(sigma=sigma, growth=max(.10, *speeds),
                                 corroborated_stationary=True)
                matched.update((i, j))
        for m in modes:
            m.setdefault('object', m['source'] + '/' + str(m['track']))
        return LocalField(modes)


class LocalField:
    def __init__(self, modes):
        self.modes = modes

    def slow_corridor_clear(self, candidate, dt, extent):
        """Only allow a low-speed pass beside a corroborated stationary vehicle.

        Extend the ego footprint longitudinally over the complete local ROI.
        An occupied lane ahead can never qualify just because it is still far
        away. Reserve extra lateral clearance for localization/box uncertainty.
        Test every other mode with its full uncertainty and velocity.
        """
        if not candidate.moving or not .2 <= candidate.command_speed <= 1.:
            return False
        stationary = [m for m in self.modes if m['corroborated_stationary']]
        if not stationary:
            return False
        others = [m for m in self.modes if not m['corroborated_stationary']]
        if others and LocalField(others).evaluate(candidate, dt, extent)[1] >= .18:
            return False
        margin = max(.45, max(m['sigma'] for m in stationary))
        # A finite length longer than all mode-center and ego displacements
        # implements a lateral-strip check even for a long extrapolated path.
        horizon = len(candidate.waypoints) * dt
        reach = max(np.linalg.norm(m['xy']) + horizon*np.linalg.norm(m['velocity'])
                    + m['radius'] for m in stationary)
        reach += max(np.linalg.norm(p, axis=1).max() for p in candidate.execution_bounds)
        expanded = (extent[0]+reach, extent[1]+margin)
        return LocalField(stationary).evaluate(candidate, dt, expanded, contact_only=True)[1] == 0.

    def evaluate(self, candidate, dt, extent, contact_only=False):
        """Integrate worst occupancy on the vehicle body and both execution bounds."""
        xy = np.asarray(candidate.waypoints)
        knots = np.arange(len(xy) + 1) * dt
        count = int(math.ceil(knots[-1] / .1))
        times = np.linspace(0., knots[-1], count + 1)
        def sample(path):
            nodes = np.vstack([np.zeros((1, 2)), path])
            return np.column_stack([np.interp(times, knots, col) for col in nodes.T])
        nominal = sample(xy)
        low, high = map(sample, candidate.execution_bounds)
        center = .5 * (low + high)
        delta = np.diff(nominal, axis=0, prepend=np.zeros((1, 2)))
        heading = np.arctan2(delta[:, 0], delta[:, 1])
        for k in range(1, len(heading)):
            if np.linalg.norm(delta[k]) < 1e-6:
                heading[k] = heading[k-1]
        turn_pad = np.zeros(len(times))
        for bound in (low, high):
            tangent = np.diff(bound, axis=0, prepend=np.zeros((1, 2)))
            angle = np.arctan2(tangent[:, 0], tangent[:, 1])
            moving = np.linalg.norm(tangent, axis=1) > 1e-6
            turn_pad = np.maximum(turn_pad, np.where(moving, 2.*np.abs(np.sin(
                .5*(angle-heading)))*np.linalg.norm(extent), 0.))
        forward = np.column_stack([np.sin(heading), np.cos(heading)])
        right = np.column_stack([np.cos(heading), -np.sin(heading)])
        # Enclose all three center paths along both body axes.
        def half_width(direction, size):
            return size + turn_pad + np.maximum.reduce([
                np.abs(((p-center)*direction).sum(axis=1)) for p in (low, high, nominal)])
        half_l = half_width(forward, extent[0])
        half_w = half_width(right, extent[1])
        occupancy = np.zeros(len(times))
        for mode in self.modes:
            rel = mode['xy'] + np.outer(times, mode['velocity']) - center
            along = np.abs((rel * forward).sum(axis=1)) - half_l
            across = np.abs((rel * right).sum(axis=1)) - half_w
            if mode['box']:
                # Project the measured target footprint onto the two ego body
                # axes. This encloses a rotated rectangle and separates a parked
                # car beside the lane from one projecting into it.
                length, width = mode['box']
                difference = mode['heading'] - heading
                cs, sn = np.abs(np.cos(difference)), np.abs(np.sin(difference))
                dx = np.maximum(0., across - length*sn - width*cs)
                dy = np.maximum(0., along - length*cs - width*sn)
                gap = np.hypot(dx, dy)
            else:
                gap = np.maximum(0., np.hypot(np.maximum(across, 0.),
                                             np.maximum(along, 0.)) - mode['radius'])
            sigma = mode['sigma'] + mode['growth'] * times
            if contact_only:
                risk = (gap <= 1e-6).astype(float)
            else:
                risk = (.35 + .65 * mode['confidence']) * np.exp(-.5 * (gap / sigma)**2)
            occupancy = np.maximum(occupancy, risk)
        return float(np.trapz(occupancy, times)), float(occupancy.max())


class ClearGate:
    def __init__(self):
        self.count = 0
        self.last = None

    def update(self, now, clear):
        if self.last is not None and (now < self.last or now - self.last > .31):
            self.count = 0
        if not clear:
            self.count = 0
        elif now != self.last:
            self.count += 1
        self.last = now
        return self.count >= 3
