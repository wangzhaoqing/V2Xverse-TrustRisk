"""Retain valid C2 samples; refine only controller-incompatible long chords."""
import numpy as np
from .endpoint_sampling import stations


def sample_curve(curve,length):
    parameter = stations(float(length))
    for _ in range(8):
        points = curve(parameter)
        if not np.isfinite(points).all():
            return None
        gap = np.linalg.norm(np.diff(points,axis=0),axis=1)
        bad = np.flatnonzero(gap>1.+1e-6)
        if not len(bad):
            return points
        inserted = []
        for i in bad:
            parts = int(np.ceil(gap[i]/.2))
            if parts>4096:
                return None
            inserted.extend(np.linspace(parameter[i],parameter[i+1],parts+1)[1:-1])
        if len(parameter)+len(inserted)>4096:
            return None
        parameter = np.unique(np.r_[parameter,inserted])
    return None
