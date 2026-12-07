"""Measured point-support layer, not a free-cell or safe-trajectory certificate.

Preserves the current crossing guard's beam/height tolerances, generalized to
arbitrary queries with an explicit ground elevation. No object truth, semantic
labels, detector boxes or scenario identifiers are inputs. Each physical sensor
has one timestamped raw scan; rotating a model view adds no visibility evidence.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial import cKDTree

# Existing visible_ribbon observation tolerances, not calibrated probabilities.
OCCUPIED_RADIUS=.36
PASS_RADIUS=.18
BEYOND_MARGIN=.4
OCCUPIED_HEIGHT=(.20,2.)
PASS_HEIGHT=(.35,1.8)
HEIGHT_SEPARATION=.25


@dataclass(frozen=True)
class Scan:
    source: str
    stamp: float
    origin: np.ndarray
    endpoints: np.ndarray


def calibrated_scan(source, stamp, raw_points, sensor_to_world):
    """Use the actual measured sensor transform, including pitch and roll.

    The caller supplies own/calibrated infrastructure poses, never another
    actor's state. A planar detector pose is insufficient for this 3-D ray
    layer. Invalid transforms are rejected instead of silently flattened.
    """
    matrix=np.asarray(sensor_to_world,dtype=float)
    points=np.asarray(raw_points,dtype=float)
    if (matrix.shape!=(4,4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3],[0,0,0,1],atol=1e-9,rtol=0)
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-6,rtol=0)
            or abs(np.linalg.det(matrix[:3,:3])-1.)>1e-6):
        raise ValueError('A rigid measured sensor-to-world matrix is required')
    if points.ndim!=2 or points.shape[1]<3 or not np.isfinite(points[:,:3]).all():
        raise ValueError('Invalid raw returns')
    return Scan(source,stamp,matrix[:3,3].copy(),points[:,:3]@matrix[:3,:3].T+matrix[:3,3])


class VisibilityEvidence:
    def __init__(self, scans, now, ttl=.65):
        if not math.isfinite(now) or not math.isfinite(ttl) or ttl<0:
            raise ValueError('Invalid evidence time')
        self.now=float(now);self.ttl=float(ttl);self.scans=[];self.rejected=[]
        seen=set()
        for scan in scans:
            if not scan.source or scan.source in seen:
                raise ValueError('One raw scan per physical sensor; duplicate views are not sensors')
            seen.add(scan.source)
            origin=np.asarray(scan.origin,dtype=float);ends=np.asarray(scan.endpoints,dtype=float)
            if (origin.shape!=(3,) or ends.ndim!=2 or ends.shape[1]!=3
                    or not np.isfinite(origin).all() or not np.isfinite(ends).all()):
                raise ValueError('Invalid calibrated measured scan')
            if not math.isfinite(scan.stamp) or not -1e-6<=now-scan.stamp<=ttl:
                self.rejected.append(dict(source=scan.source,reason='stale_or_future'));continue
            rays=ends-origin;ranges=np.linalg.norm(rays[:,:2],axis=1)
            valid=ranges>.5;ends=ends[valid];rays=rays[valid];ranges=ranges[valid]
            if len(ends)==0:
                self.rejected.append(dict(source=scan.source,reason='no_usable_returns'));continue
            angles=np.arctan2(rays[:,1],rays[:,0]);order=np.argsort(angles)
            angles=angles[order]
            self.scans.append(dict(source=scan.source,stamp=scan.stamp,origin=origin.copy(),
                ends=ends.copy(),rays=rays,ranges=ranges,
                order=np.tile(order,3),angles=np.r_[angles-2*np.pi,angles,angles+2*np.pi],
                tree=cKDTree(ends[:,:2])))

    def query(self, xyz_ground):
        """Classify query points; z is measured/map ground elevation at each XY.

        Missing ground (NaN z) remains unknown. Positive evidence means two
        height-separated measured rays passed near the query before a farther
        return. It says nothing about unsampled space between queries, hidden
        actors, semantic ownership, or future occupancy.
        """
        q=np.asarray(xyz_ground,dtype=float)
        if q.ndim!=2 or q.shape[1]!=3 or not np.isfinite(q[:,:2]).all():
            raise ValueError('Expected finite query XY with optional unknown ground z')
        occupied=np.zeros(len(q),dtype=bool);observed=np.zeros(len(q),dtype=bool)
        ground_valid=np.isfinite(q[:,2]);receipts=[]
        for scan in self.scans:
            origin=scan['origin'];delta=q[:,:2]-origin[:2];distances=np.linalg.norm(delta,axis=1)
            bearing=np.arctan2(delta[:,1],delta[:,0])
            spread=np.arcsin(np.minimum(1.,OCCUPIED_RADIUS/np.maximum(distances,1e-12)))
            low=np.searchsorted(scan['angles'],bearing-spread)
            high=np.searchsorted(scan['angles'],bearing+spread,side='right')
            source_occupied=np.zeros(len(q),dtype=bool);source_observed=np.zeros(len(q),dtype=bool)
            neighbors=scan['tree'].query_ball_point(q[:,:2],OCCUPIED_RADIUS)
            for i in np.flatnonzero(ground_valid):
                ids=np.asarray(neighbors[i],dtype=int)
                heights=scan['ends'][ids,2]-q[i,2]
                source_occupied[i]=bool(((heights>OCCUPIED_HEIGHT[0]) & (heights<OCCUPIED_HEIGHT[1])).any())
                if distances[i]<=BEYOND_MARGIN:continue
                ids=scan['order'][low[i]:high[i]]
                ids=ids[scan['ranges'][ids]>distances[i]+BEYOND_MARGIN]
                if len(ids)<2:continue
                ratio=distances[i]/scan['ranges'][ids]
                offset=scan['rays'][ids,:2]*ratio[:,None]-delta[i]
                height=origin[2]+scan['rays'][ids,2]*ratio-q[i,2]
                ok=(np.sum(offset*offset,axis=1)<PASS_RADIUS**2) & (height>=PASS_HEIGHT[0]) & (height<=PASS_HEIGHT[1])
                source_observed[i]=bool(ok.sum()>=2 and np.ptp(height[ok])>=HEIGHT_SEPARATION)
            occupied|=source_occupied;observed|=source_observed
            receipts.append(dict(source=scan['source'],stamp=scan['stamp'],
                occupied_queries=int(source_occupied.sum()),observed_queries=int(source_observed.sum())))
        observed &= ~occupied
        state=np.zeros(len(q),dtype=np.uint8) # 0 unknown,1 sampled ray support,2 occupied return.
        state[observed]=1;state[occupied]=2
        return dict(state=state,occupied=occupied,ray_supported=observed,
            unknown=~(occupied|observed),ground_valid=ground_valid,
            free_space_certified=np.zeros(len(q),dtype=bool),sources=receipts,
            rejected=list(self.rejected),contract='measured_point_support_v1_not_free_cell_certificate')
