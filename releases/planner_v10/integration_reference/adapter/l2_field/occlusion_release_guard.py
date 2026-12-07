"""Keep a latched crossing in a fixed world frame while ego brakes.

Only observed ego/RSU tracks and ego's measured planning pose enter the guard.
It cannot declare the space clear from a missing detector box.
"""
import math

import numpy as np

try:
    from .occlusion_guard import OcclusionGuard, screens_pedestrian
except ImportError:
    from occlusion_guard import OcclusionGuard, screens_pedestrian


def visible_ribbon(pending, sensors):
    """Positive sampled free-ray evidence across the last observed approach.

    Two height-separated rays must pass a cell and end beyond it. Any near-body
    return in that cell from either scanner vetoes release. Partial coverage
    has no clearing effect. This is a release observation, not a path certificate.
    """
    if len(sensors)!=2:
        return False
    width = pending['width']+.7
    left = min(-width,pending['initial_x']-.5)
    right = max(width,pending['initial_x']+.5)
    cross = pending['cross_y']
    cross_width = pending['length']+1.
    xs = np.linspace(left,right,int(math.ceil((right-left)/.4))+1)
    ys = np.linspace(cross-cross_width,cross+cross_width,int(math.ceil(2.*cross_width/.4))+1)
    xx,yy = np.meshgrid(xs,ys)
    cells = np.column_stack((xx.ravel(),yy.ravel()))
    clear = np.zeros(len(cells),dtype=bool)
    for origin, ends in sensors:
        ends = ends[np.isfinite(ends).all(axis=1)]
        rays = ends-origin
        ranges = np.linalg.norm(rays[:,:2],axis=1)
        valid = ranges > .5
        ends,rays,ranges = ends[valid],rays[valid],ranges[valid]
        if not len(ends):
            return False
        angles = np.arctan2(rays[:,1],rays[:,0])
        order = np.argsort(angles)
        order = np.tile(order,3)
        angles = np.sort(angles)
        angles = np.concatenate([angles-2.*np.pi,angles,angles+2.*np.pi])
        delta = cells-origin[:2]
        distances = np.linalg.norm(delta,axis=1)
        if (distances <= .4).any():
            return False
        bearing = np.arctan2(delta[:,1],delta[:,0])
        spread = np.arcsin(np.minimum(1.,.36/distances))
        low = np.searchsorted(angles,bearing-spread)
        high = np.searchsorted(angles,bearing+spread,side='right')
        for i, (a,b) in enumerate(zip(low,high)):
            ids = order[a:b]
            xy = ends[ids,:2]-cells[i]
            occupied = (np.sum(xy*xy,axis=1)<=.36**2) & (ends[ids,2]>.20) & (ends[ids,2]<2.)
            if occupied.any():
                return False
            if clear[i]: continue
            selected = ids[ranges[ids] > distances[i]+.4]
            if len(selected)<2: continue
            offset = rays[selected,:2]*(distances[i]/ranges[selected])[:,None]-delta[i]
            height = origin[2]+rays[selected,2]*(distances[i]/ranges[selected])
            within = (np.sum(offset*offset,axis=1)<.18**2) & (height>=.35) & (height<=1.8)
            if within.sum()>=2 and np.ptp(height[within])>=.25: clear[i]=True
    return bool(clear.all())


def measured_coverage(pending, agent, packets, actor, ground):
    if not packets or packets[1] is None or ground is None:
        return False
    from .low_obstacle_field import transform_cloud
    ego,rsu,position = packets
    pose = actor.get_transform()
    body_to_world = np.asarray(pose.get_matrix())
    rsu_to_world = np.asarray(agent.rsu[0].lidar_pose.get_matrix())
    rsu_to_world[:3,3]=position
    mounts = (np.asarray(agent.lidar_pose.get_matrix()),
              np.asarray(pose.get_inverse_matrix())@rsu_to_world)
    planes = []
    for scan,mount in zip((ego,rsu),mounts):
        body = transform_cloud(np.vstack((np.zeros(3),scan)),mount)
        world = transform_cloud(body,body_to_world)
        xy = (world[:,:2]-pending['origin'])@pending['basis']
        # Height above the same observed planar ground used by the low-return
        # supplement. Linear interpolation along a ray preserves this height.
        z = body[:,2]-body[:,0]*ground[0]-body[:,1]*ground[1]-ground[2]
        pts = np.column_stack((xy,z))
        planes.append((pts[0],pts[1:]))
    return visible_ribbon(pending,planes)


class ConfirmedCrossingGuard:
    def __init__(self):
        self.baseline = OcclusionGuard()
        self.pending = None
        self.clear_since = None
        self.clear_reason = None
        self.last_time = -math.inf
        self.last_release = None

    @staticmethod
    def basis(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[-s,c],[c,s]])

    def evaluate(self, level, native_speed, reason, tracks, ego_speed, extent, now, origin, yaw, coverage=None):
        if now < self.last_time:
            self.__init__()
        if now-self.last_time>.201:
            self.clear_since = None
            self.clear_reason = None
            if self.pending is not None:
                self.pending.pop('stationary_anchor',None)
                self.pending.pop('stationary_since',None)
        self.last_time = now
        self.last_release = None
        native = self.baseline.evaluate(level,native_speed,reason,tracks,ego_speed,extent,now)
        origin, basis = np.asarray(origin), self.basis(yaw)
        if self.pending is None:
            if not native or native['reason'] != 'screened_reachable_pedestrian':
                return native
            track = next(t for t in tracks if [t['source'],t['id']] == native['pedestrian'] and t['label']==1)
            xy = np.asarray(track['xy'][0])
            self.pending = dict(origin=origin.copy(),basis=basis.copy(),cross_y=float(xy[1]),
                                initial_side=1. if xy[0]>=0. else -1., initial_x=float(xy[0]),
                                last_position=origin+basis@xy, last_seen=now-float(track.get('age',0.)),
                                initial_key=native['pedestrian'],current_key=native['pedestrian'],
                                opened=now, length=float(extent[0]), width=float(extent[1]))
            return native

        pending = self.pending
        cars = [t for t in tracks if t['label']==0]
        hypotheses = []
        for track in tracks:
            if track['label']!=1 or float(track.get('age',math.inf))>.21:
                continue
            world = np.asarray(track['xy']) @ basis.T + origin
            xy = (world-pending['origin']) @ pending['basis']
            # A lost and reacquired person may have a new tracker ID. Accept only
            # observations consistent in crossing station and finite walking reach.
            if abs(xy[0,1]-pending['cross_y']) > pending['length']+1.:
                continue
            distance = float(np.linalg.norm(world[0]-pending['last_position']))
            reach = .7+4.*max(0.,now-pending['last_seen'])
            if distance > reach:
                continue
            radius = math.hypot(*track['extent'])
            margin = pending['width']+radius+.4
            side = xy[:,0]*pending['initial_side']
            clear_other_side = bool(np.all(side < -margin))
            # Returning to the known safe side requires observed retreat beyond
            # its original approach, including the complete forecast footprint.
            retreat = bool(np.all(side > max(margin,abs(pending['initial_x'])+1.0)))
            observed = track['source']=='rsu' or not any(
                screens_pedestrian(car,track['xy'][0]) for car in cars)
            hypotheses.append((distance,world[0],track,observed and (clear_other_side or retreat),observed))

        clear_reason = 'observed_crossing_clear'
        if hypotheses:
            nearest = min(hypotheses,key=lambda h:h[0])
            pending['last_position'] = nearest[1]
            pending['last_seen'] = now-float(nearest[2]['age'])
            pending['current_key'] = [nearest[2]['source'],nearest[2]['id']]
            # All plausible current associations must clear. A second VRU on
            # the stripe, or a fresh but still occluded box, retains the stop.
            clear = all(h[3] for h in hypotheses)
            stationary = all(h[4] and float(h[2].get('confidence',0.)) >= .5
                             and np.max(np.linalg.norm(np.asarray(h[2]['xy']) -
                                     np.asarray(h[2]['xy'][0]),axis=1)) <= .4
                             for h in hypotheses)
            anchor = pending.get('stationary_anchor')
            if not stationary:
                pending.pop('stationary_anchor',None)
                pending.pop('stationary_since',None)
            elif anchor is None or any(np.linalg.norm(h[1]-anchor) > .25 for h in hypotheses):
                pending['stationary_anchor'] = nearest[1].copy()
                pending['stationary_since'] = now
            settled = (stationary and 'stationary_since' in pending
                       and now-pending['stationary_since'] >= 1.-1e-6)
            if (not clear and settled and level<=2 and abs(ego_speed)<=.1
                    and not (native and native['reason']=='native_vru_emergency')):
                clear = True
                clear_reason = 'visible_stationary_vru_return_to_certified_l2_search'

        else:
            pending.pop('stationary_anchor',None)
            pending.pop('stationary_since',None)
            clear = False
            if level<=2 and coverage and now-pending['last_seen']>.4:
                clear = coverage(pending)
                clear_reason = 'dual_lidar_crossing_ribbon_observed_clear'
        if clear:
            if self.clear_since is None or self.clear_reason != clear_reason:
                self.clear_since = now
                self.clear_reason = clear_reason
            elif now-self.clear_since >= .4-1e-6:
                self.last_release = dict(reason=clear_reason, opened_s=pending['opened'],
                    clear_since_s=self.clear_since, cleared_s=now, last_track=pending['current_key'])
                self.pending = None
                self.clear_since = None
                self.baseline.last_screened = -math.inf
                if native and native['reason']=='native_vru_emergency':
                    return native
                if native and native['reason']=='screened_reachable_pedestrian':
                    cleared_keys = [[h[2]['source'],h[2]['id']] for h in hypotheses if h[3]]
                    if native['pedestrian'] not in cleared_keys:
                        # An independent screened crossing starts its own episode.
                        return self.evaluate(level,native_speed,reason,tracks,ego_speed,
                                             extent,now,origin,yaw,coverage)
                return None
        else:
            self.clear_since = None
        if native and native['reason']=='native_vru_emergency':
            return native
        return dict(reason='awaiting_observed_crossing_clear',opened_s=pending['opened'],
                    last_measured_s=pending['last_seen'],last_track=pending['current_key'],
                    clear_since_s=self.clear_since)
