"""Causal association with an ordered public route, including repeated visits.

A spatial nearest point alone can change the current road to a much later
visit to the same junction. Keep a local arc-length cursor constrained by
own displacement. No scene state, actor truth or completion flag is used.
"""
import math

import numpy as np


class RouteProgress:
    def __init__(self, points, initial_station=None):
        self.points = np.asarray(points, dtype=float)
        self.delta = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=1)
        if (self.points.ndim != 2 or self.points.shape[1] != 2
                or not np.isfinite(self.points).all() or len(self.lengths) == 0
                or np.any(self.lengths <= 1e-6)):
            raise ValueError('A finite nondegenerate ordered route is required')
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.station = initial_station
        self.position = self.stamp = self.match = None

    def project(self, position, forward=None, station=None, travel=0.):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError('Finite own position required for route association')
        if station is None:
            indices = np.arange(len(self.delta))
            low, high = 0., float(self.arc[-1])
        else:
            # Four metres covers the own reference/rear-axle displacement
            # and ordinary lateral rejoining. Actual travel adds a causal
            # forward budget; a stationary observation cannot skip a loop.
            low = max(0., float(station)-4.-float(travel))
            high = min(float(self.arc[-1]), float(station)+4.+2.*float(travel))
            begin = int(np.searchsorted(self.arc[1:], low, side='left'))
            end = int(np.searchsorted(self.arc[:-1], high, side='right'))
            indices = np.arange(begin, end)
        delta, length = self.delta[indices], self.lengths[indices]
        fraction = np.clip(np.sum((position-self.points[indices])*delta, axis=1)/length**2,
            np.maximum(0., (low-self.arc[indices])/length),
            np.minimum(1., (high-self.arc[indices])/length))
        projected = self.points[indices]+fraction[:, None]*delta
        error = np.linalg.norm(projected-position, axis=1)
        eligible = np.ones(len(indices), dtype=bool)
        if forward is not None:
            direction = np.asarray(forward, dtype=float)
            direction /= max(float(np.linalg.norm(direction)), 1e-8)
            aligned = (delta/length[:, None]).dot(direction) >= .25
            near_aligned = aligned & (error <= float(error.min())+2.)
            if near_aligned.any():
                eligible = near_aligned
        choices = np.flatnonzero(eligible)
        best = int(choices[np.argmin(error[choices])])
        index = int(indices[best])
        progress = float(self.arc[index]+fraction[best]*self.lengths[index])
        return dict(contract='causal_ordered_public_route_v1', segment_index=index,
            segment_count=len(self.delta), fraction=float(fraction[best]),
            station_m=progress, remaining_m=float(self.arc[-1]-progress),
            error_m=float(error[best]), search_arc_m=[low, high],
            association_inputs='public_route_and_own_observed_motion_only')

    def observe(self, position, forward=None, stamp=None, station=None):
        position = np.asarray(position, dtype=float)
        if (self.match is not None and stamp is not None and stamp == self.stamp
                and np.array_equal(position, self.position) and station is None):
            return self.match
        travel = 0. if self.position is None else float(np.linalg.norm(position-self.position))
        match = self.project(position, forward, self.station if station is None else station, travel)
        self.position, self.station = position.copy(), match['station_m']
        self.stamp, self.match = stamp, match
        return match


def install_navigation(cls):
    original_init, original_observe = cls.__init__, cls.observe

    def initialize(self, points):
        original_init(self, points)
        self._route_cursor = RouteProgress(self.points, initial_station=0.)

    def observe(self, pos, rotation, step):
        original_observe(self, pos, rotation, step)
        self._route_match = self._route_cursor.observe(self.pos, -self.R[:, 1], step)

    def curvature(self, speed, step):
        if self.step != step or self.pos is None:
            raise RuntimeError('Missing/stale navigation observation')
        from navigation_control import REAR_OFFSET_M, MIN_LOOKAHEAD_M, LOOKAHEAD_SECONDS
        rear = self.pos+self.R.dot(np.array([0., REAR_OFFSET_M]))
        match = self._route_cursor.project(rear, -self.R[:, 1], self._route_match['station_m'])
        progress = match['station_m']
        lookahead = max(MIN_LOOKAHEAD_M, LOOKAHEAD_SECONDS*max(0., speed))
        aim_s = min(self.arc[-1], progress+lookahead)
        j = min(len(self.delta)-1, int(np.searchsorted(self.arc, aim_s, side='right')-1))
        aim = self.points[j]+(aim_s-self.arc[j])/self.segment_lengths[j]*self.delta[j]
        local = self.R.T.dot(aim-rear)
        denom = float(np.dot(local, local))
        value = 2.*float(local[0])/denom if denom > 1e-6 and local[1] < 0. else 0.
        return value, dict(rear_progress_m=progress, route_error_m=match['error_m'],
            local_rear_aim=local.tolist(), lookahead_m=lookahead, route_association=self._route_match)

    def recovery_path(self, step):
        if self.step != step or self.pos is None:
            raise RuntimeError('Stale public route observation')
        progress = self._route_match['station_m']
        if self.arc[-1]-progress < 12.:
            return None
        stations = progress+np.linspace(.8, 8., 10)
        points = np.column_stack([np.interp(stations, self.arc, self.points[:, i]) for i in (0, 1)])
        local = (points-self.pos).dot(self.R)
        local[:, 1] *= -1.
        return local

    cls.__init__, cls.observe = initialize, observe
    cls.curvature, cls.recovery_path = curvature, recovery_path


def navigation_match(agent):
    navigation = getattr(getattr(agent, '_tr_recovery_route_path', None), '__self__', None)
    return getattr(navigation, '_route_match', None)


def install_field(lattice, namespace):
    original = lattice.extended_reference

    def extended_reference(agent, step, distance=24., spacing=.25):
        navigation = getattr(getattr(agent, '_tr_recovery_route_path', None), '__self__', None)
        match = getattr(navigation, '_route_match', None)
        if match is None:
            return original(agent, step, distance, spacing)
        if navigation.step != step:
            raise RuntimeError('Stale causal public navigation reference')
        if not math.isfinite(distance+spacing) or min(distance, spacing) <= 0.:
            raise ValueError('Positive finite public reference distance/spacing required')
        supported = min(float(distance), match['remaining_m'])
        if supported < .1:
            return None
        stations = match['station_m']+np.linspace(min(spacing, supported/3.), supported,
            max(3, int(math.ceil(supported/spacing))))
        points = np.column_stack([np.interp(stations, navigation.arc, navigation.points[:, i]) for i in (0, 1)])
        local = (points-navigation.pos).dot(navigation.R)
        local[:, 1] *= -1.
        return local

    lattice.extended_reference = extended_reference
    namespace['extended_reference'] = extended_reference
