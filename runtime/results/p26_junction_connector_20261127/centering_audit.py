"""Recompute the added preference against staged rows independently of the planner."""

import hashlib
import json
from math import isclose

import numpy as np


def independent_polyline(frame):
    if not frame.get('active_owned') or frame['original_level'] not in (0, 1):
        return None
    alignment = frame.get('nominal_alignment') or {}
    if not alignment.get('heading_error_deg', float('inf')) <= 15.:
        return None
    published = np.asarray(frame['published_reference'], dtype=float)
    if len(published) < 2:
        return None
    remaining = np.linalg.norm(np.diff(np.vstack((np.zeros((1, 2)), published)), axis=0), axis=1).sum()
    if not remaining <= 18.:
        return None
    points = np.asarray(frame['reference'], dtype=float)
    if len(points) < 2:
        return None
    initial = points[1] - points[0]
    norm = np.linalg.norm(initial)
    if not norm > 1e-6 or not np.isfinite(norm):
        return None
    return np.vstack((points[0] - initial * (3. / norm), points))


def independent_cost(polyline, waypoints):
    if polyline is None:
        return 0.
    path = np.vstack((np.zeros((1, 2)), np.asarray(waypoints, dtype=float)))
    arc = np.r_[0., np.linalg.norm(path[1:] - path[:-1], axis=1).cumsum()]
    limits = np.arange(7, dtype=float).clip(0., arc[-1])
    indices = np.clip(np.searchsorted(arc, limits, side='right'), 1, len(path)-1)
    spans = arc[indices] - arc[indices-1]
    fractions = np.divide(limits-arc[indices-1], spans, out=np.zeros_like(limits), where=spans>0.)
    samples = path[indices-1]*(1.-fractions[:, None])+path[indices]*fractions[:, None]

    segments = np.diff(polyline, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    supported = lengths > 1e-4
    unit = segments[supported] / lengths[supported, None]
    local = samples[:, None] - polyline[:-1][supported]
    projection = np.clip(np.sum(local * unit, axis=2), 0., lengths[supported])
    distances = np.linalg.norm(local - projection[:, :, None]*unit, axis=2).min(axis=1)
    forward = distances[1:]
    return 5. * float((forward @ forward) / len(forward)) + 8. * max(0., float(max(forward)-distances[0])) ** 2


class CenteringAudit:
    def __init__(self):
        self.frame_count = 0
        self.enabled_frames = 0
        self.candidate_count = 0
        self.first_mismatch = None

    def row(self, row):
        candidates = row['candidates']
        if not candidates:
            return
        reference = independent_polyline(row)
        self.frame_count += 1
        self.enabled_frames += reference is not None
        for item in candidates:
            corridor = item['corridor']
            expected = independent_cost(reference, item['xy'])
            base = corridor['weight'] * corridor['load']
            observed = [corridor.get('spatial_preference_cost'), corridor.get('terminal_centering_cost'),
                        corridor['cost']]
            self.candidate_count += 1
            if self.first_mismatch is None and not all(
                isinstance(value, (int, float)) and isclose(value, target, rel_tol=1e-9, abs_tol=1e-9)
                for value, target in zip(observed, (base, expected, base+expected))
            ):
                self.first_mismatch = row['step']

    def finish(self, result, folder, identity):
        names = ('l2_field/risk_planner.py', 'l2_field/terminal_centering.py', 'policy_manifest.json')
        pinned = all(identity['sha256'].get(name) == hashlib.sha256((folder/name).read_bytes()).hexdigest()
                     for name in names)
        manifest = json.loads((folder/'policy_manifest.json').read_text())
        result['checks']['terminal_centering_rebuilt'] = bool(
            pinned and manifest.get('terminal_centering_contract') == 'soft_public_route_recovery_centering_v1'
            and self.first_mismatch is None
        )
        result['progressive']['terminal_centering'] = dict(source_pinned=pinned, frame_count=self.frame_count,
            enabled_frames=self.enabled_frames, candidate_count=self.candidate_count,
            first_mismatch_step=self.first_mismatch)
        return result
