"""Exact memoization of the native planner's pure geometry calculations.

Keys contain complete normalized numeric inputs; changed points never reuse
an old answer. Formulae, geometry resolution and safety thresholds stay in
the original routines. Array results are copied so callers cannot corrupt
cached values. The small LRU bounds memory independently of route length.
"""
from functools import lru_cache
import math

import numpy as np


def install(module):
    if getattr(module,'_round_native_geometry_reuse',False):
        return
    manager = module.MultiLevelDecisionManager
    project = manager._project_point_to_path
    yaws = module.path_yaws
    sample = module.sample_polyline

    @lru_cache(maxsize=512)
    def path_features(path_data,count):
        path = np.frombuffer(path_data,dtype=np.float32).reshape(count,2)
        segments = path[1:]-path[:-1]
        squared = np.sum(segments*segments,axis=1)
        arc = manager._arc_length(path)
        return path,segments,squared,arc

    @lru_cache(maxsize=4096)
    def project_cached(point_data,path_data,count):
        point = np.frombuffer(point_data,dtype=np.float32)
        path,segments,squared,arc = path_features(path_data,count)
        if len(segments)<2 or not (np.isfinite(point).all() and np.isfinite(squared).all()):
            return project(point,path)
        relative = point-path[:-1]
        ratio = np.zeros(len(segments),dtype=np.float32)
        valid = squared>=1e-8
        ratio[valid] = np.einsum('ij,ij->i',relative[valid],segments[valid])/squared[valid]
        ratio = np.clip(ratio,0.,1.)
        approximate = np.linalg.norm(point-(path[:-1]+ratio[:,None]*segments),axis=1)
        if not np.isfinite(approximate).all():
            return project(point,path)
        # Screening only: recompute all possible winners with the original
        # scalar dot/norm and original tie ordering. This allowance is for
        # float32 arithmetic error, not a driving/safety threshold.
        allowance = 128.*np.finfo(np.float32).eps*(1.+float(np.max(np.abs(point)))+float(np.max(np.abs(path))))
        possible = np.flatnonzero(approximate<=float(approximate.min())+allowance)
        best_distance,best_s,best_index = float('inf'),0.,0
        for index in possible:
            if squared[index]<1e-8:
                fraction,projection = 0.,path[index]
            else:
                fraction = float(np.dot(point-path[index],segments[index])/squared[index])
                fraction = min(max(fraction,0.),1.)
                projection = path[index]+fraction*segments[index]
            distance = float(np.linalg.norm(point-projection))
            if distance<best_distance:
                best_distance = distance
                best_s = float(arc[index]+fraction*math.sqrt(max(float(squared[index]),0.)))
                best_index = int(index)
        return best_s,best_distance,best_index

    def project_reuse(point,path):
        point = np.asarray(point,dtype=np.float32)[:2]
        path = np.asarray(path,dtype=np.float32)[:,:2]
        return project_cached(point.tobytes(),path.tobytes(),len(path))

    @lru_cache(maxsize=1024)
    def yaws_cached(data,count):
        return yaws(np.frombuffer(data,dtype=float).reshape(count,2))

    def yaws_reuse(points):
        points = np.asarray(points,dtype=float)
        return yaws_cached(points.tobytes(),len(points)).copy()

    @lru_cache(maxsize=1024)
    def sample_cached(data,count,spacing):
        return sample(np.frombuffer(data,dtype=float).reshape(count,2),spacing).copy()

    def sample_reuse(points,spacing=.4):
        points = np.asarray(points,dtype=float)
        return sample_cached(points.tobytes(),len(points),float(spacing)).copy()

    manager._project_point_to_path = staticmethod(project_reuse)
    module.path_yaws,module.sample_polyline = yaws_reuse,sample_reuse
    module._round_native_geometry_reuse = dict(project=project_cached,features=path_features,
        yaws=yaws_cached,sample=sample_cached)
