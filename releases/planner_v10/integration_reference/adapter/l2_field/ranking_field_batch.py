"""Amortize forecast interpolation only during one moving-pool ranking pass."""
from pathlib import Path
import shutil

import numpy as np
from .forecast_layers import maximum as risk_maximum


class RankingQuery:
    """Evaluate every forecast on all stations in one broadcasted operation."""

    def __init__(self, field):
        self.field = field
        self._grid = None

    def _prepare(self, times):
        if self._grid is not None and np.array_equal(times, self._grid):
            return
        centers_x, centers_y, sigmas = [], [], []
        yaw, sy, cy, half_length, half_width, confidence = [], [], [], [], [], []
        for track in self.field.tracks:
            xy = np.asarray(track['xy'])
            knots = np.arange(len(xy)) * self.field.dt
            if np.min(times) < 0 or np.max(times) > knots[-1]+1e-6:
                raise ValueError('Query outside prediction horizon')
            centers_x.append(np.interp(times, knots, xy[:, 0]))
            centers_y.append(np.interp(times, knots, xy[:, 1]))
            sigmas.append(np.interp(times, knots, track['sigma']))
            angle = track['yaw']
            yaw.append(angle)
            sy.append(np.sin(angle))
            cy.append(np.cos(angle))
            sizes = track.get('extent_knots')
            if sizes is None:
                half_length.append(np.full(times.shape,track['extent'][0]))
                half_width.append(np.full(times.shape,track['extent'][1]))
            else:
                sizes = np.asarray(sizes)
                half_length.append(np.interp(times,knots,sizes[:,0]))
                half_width.append(np.interp(times,knots,sizes[:,1]))
            confidence.append(.5+.5*track['confidence'])
        self.xx, self.yy, self.sigma = map(np.asarray, (centers_x, centers_y, sigmas))
        self.yaw, self.sy, self.cy, self.weight = (
            np.asarray(values)[:,None] for values in (yaw,sy,cy,confidence))
        self.length, self.width = np.asarray(half_length), np.asarray(half_width)
        self.ceiling = np.asarray([risk_maximum(t) for t in self.field.tracks])[:,None]
        self._grid = times.copy()

    def __call__(self, x, y, times, heading, length, width):
        if not self.field.tracks:
            return np.zeros(np.broadcast(x, y, times).shape)
        self._prepare(times)
        dx, dy = x-self.xx, y-self.yy
        cos_d = np.abs(np.cos(heading-self.yaw))
        sin_d = np.abs(np.sin(heading-self.yaw))
        sh, ch = np.sin(heading), np.cos(heading)
        gap = np.maximum.reduce((
            np.abs(dx*self.sy+dy*self.cy)-self.length-length*cos_d-width*sin_d,
            np.abs(dx*self.cy-dy*self.sy)-self.width-width*cos_d-length*sin_d,
            np.abs(dx*sh+dy*ch)-length-self.length*cos_d-self.width*sin_d,
            np.abs(dx*ch-dy*sh)-width-self.width*cos_d-self.length*sin_d))
        tail = self.weight*np.exp(-.5*(np.maximum(0.,gap)/self.sigma)**2)
        return np.max(self.ceiling*np.where(gap<=0.,1.,tail),axis=0)


def stage(folder):
    package = Path(folder)/'l2_field'
    shutil.copyfile(str(Path(__file__)),str(package/'ranking_field_batch.py'))
    fields = package/'field.py'
    planner = package/'risk_planner.py'
    changes = [(fields, '    def score(self, candidate, dt, extent):',
                '    def score(self, candidate, dt, extent, query=None):'),
               (fields, '        risk = self.query(center[:, 0], center[:, 1], times, heading,',
                '''        if query is None:
            query = self.query
        risk = query(center[:, 0], center[:, 1], times, heading,'''),
               (planner, '            corridor=CompleteCorridorPreference(field,self._effective_extent)',
                '''            from .ranking_field_batch import RankingQuery
            ranking_query = RankingQuery(field)
            corridor=CompleteCorridorPreference(field,self._effective_extent)'''),
               (planner, 'mean,peak=field.score(candidate,manager.planner_dt,self._effective_extent)',
                'mean,peak=field.score(candidate,manager.planner_dt,self._effective_extent,ranking_query)')]
    for path, before, after in changes:
        source = path.read_text()
        if source.count(before) != 1:
            raise ValueError('Ranking staging mismatch: '+str(path))
        path.write_text(source.replace(before,after))
