"""C2 endpoint-pose joins when intermediate route anchors are infeasible.

A lateral localization error must not become fictitious travelled arc before
joining the route. These curves solve the endpoint boundary problem directly;
the common road, controller, kinematic and collision handling still applies.
"""
import numpy as np
from scipy.interpolate import make_interp_spline

from .curve_sampling import sample_curve


def geometry(reference,shift,curvature,scale):
    route = np.asarray(reference,dtype=float)
    keep = np.r_[True,np.linalg.norm(np.diff(route,axis=0),axis=1)>1e-7]
    route = route[keep]
    if len(route)<2:
        return None
    direction = route[-1]-route[-2]
    direction /= np.linalg.norm(direction)
    goal = route[-1]+float(shift)*np.asarray([direction[1],-direction[0]])
    length = float(np.linalg.norm(goal))*float(scale)
    if length<=.25:
        return None
    curve = make_interp_spline([0.,length],np.vstack(([0.,0.],goal)),k=5,
        bc_type=([(1,[0.,1.]),(2,[float(curvature),0.])],
                 [(1,direction),(2,[0.,0.])]))
    values = sample_curve(curve,length)
    return values[1:] if values is not None else None
