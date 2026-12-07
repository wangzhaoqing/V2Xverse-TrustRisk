"""Local vertical reference sampled along the current public Driving lane."""
import bisect
import math

import numpy as np


class LaneGrade:
    def __init__(self, wp, samples, offset, actor_z):
        self.road = wp.road_id
        self.section = wp.section_id
        self.lane = wp.lane_id
        self.s = [item[0] for item in samples]
        self.x = [item[1] for item in samples]
        self.y = [item[2] for item in samples]
        self.z = [item[3] + offset for item in samples]
        self.actor_z = actor_z
        self.flat = max(self.z)==min(self.z)==actor_z
        self.xy = np.column_stack((self.x,self.y))
        self.segments = np.diff(self.xy,axis=0)
        self.segment_lengths_sq = np.sum(self.segments**2,axis=1)

    def compatible(self, key):
        road, section, lane = key
        return (road == self.road and section == self.section
                and lane*self.lane > 0 and abs(lane-self.lane) <= 1)

    def shadow_height(self, point):
        """Independent local-deck height at this XY for a foreign-road veto."""
        relative = np.asarray(point) - self.xy[:-1]
        weight = np.sum(relative*self.segments,axis=1)/self.segment_lengths_sq
        clipped = np.clip(weight,0.,1.)
        distances = np.sum((relative-clipped[:,None]*self.segments)**2,axis=1)
        i = int(np.argmin(distances))
        if distances[i] > 64. or (i==0 and weight[i]<0.) or (i==len(weight)-1 and weight[i]>1.):
            return self.actor_z
        return self.z[i]+clipped[i]*(self.z[i+1]-self.z[i])

    def checked_reference(self, wp, point, height):
        reference = self.expected(wp,point)
        if not self.flat and reference == self.actor_z and abs(height-reference)<=.5:
            shadow = self.shadow_height(point)
            if abs(height-shadow) > abs(height-reference):
                reference = shadow
        return reference

    def checked_array(self,key,station,points,heights):
        reference = np.broadcast_to(self.expected_array(key,station,points),heights.shape).copy()
        if self.flat:
            return reference
        for i in np.flatnonzero((reference==self.actor_z) & (np.abs(heights-reference)<=.5)):
            shadow=self.shadow_height(points[i])
            if abs(heights[i]-shadow)>abs(heights[i]-reference[i]):
                reference[i]=shadow
        return reference

    def expected(self, wp, point):
        if wp.is_junction or not self.compatible((wp.road_id, wp.section_id, wp.lane_id)):
            return self.actor_z
        s = wp.s
        index = bisect.bisect_right(self.s,s)-1
        if index < 0 or index >= len(self.s)-1:
            return self.actor_z
        weight = (s-self.s[index])/(self.s[index+1]-self.s[index])
        def interpolate(values):
            return values[index] + weight*(values[index+1]-values[index])
        if math.hypot(point[0]-interpolate(self.x),point[1]-interpolate(self.y)) > 8.:
            return self.actor_z
        return interpolate(self.z)

    def expected_array(self,key,station,points):
        if not self.compatible(key):
            return self.actor_z
        valid = (station >= self.s[0]) & (station < self.s[-1])
        dx = points[:,0] - np.interp(station,self.s,self.x)
        dy = points[:,1] - np.interp(station,self.s,self.y)
        return np.where(valid & (dx*dx+dy*dy<=64.), np.interp(station,self.s,self.z), self.actor_z)


def build_grade(manager, road, transform):
    loc = transform.location
    key = (road, float(manager._current_timestamp), loc.x, loc.y, loc.z)
    previous = getattr(manager,'_road_grade_context',None)
    if previous is not None and previous[0] == key:
        return previous[1]
    if not callable(getattr(road, "get_waypoint_xodr", None)):
        return None
    anchor = road.get_waypoint(loc,project_to_road=False)
    grade = None
    if (anchor is not None and not anchor.is_junction and manager._lane_type_is_driving(anchor)
            and abs(anchor.transform.location.z-loc.z) <= .5):
        def sample(wp):
            pos = wp.transform.location
            return wp.s,pos.x,pos.y,pos.z
        center = sample(anchor)
        branches = []
        for sign in (-1,1):
            branch = []
            previous = center
            for i in range(1,41):
                station = anchor.s + sign*.5*i
                if station < 0.:
                    break
                wp = road.get_waypoint_xodr(anchor.road_id,anchor.lane_id,station)
                if (wp is None or wp.is_junction or wp.road_id != anchor.road_id
                        or wp.section_id != anchor.section_id or wp.lane_id != anchor.lane_id
                        or abs(wp.s-station) > .01 or not manager._lane_type_is_driving(wp)):
                    break
                item = sample(wp)
                ds = math.hypot(item[1]-previous[1],item[2]-previous[2])
                if not .2 < ds < 1. or abs(item[3]-previous[3]) > .15*ds:
                    break
                branch.append(item)
                previous = item
            branches.append(branch)
        samples = list(reversed(branches[0]))+[center]+branches[1]
        if len(samples) >= 2:
            grade = LaneGrade(anchor,samples,loc.z-center[3],loc.z)
            if grade.flat:
                grade = None
    manager._road_grade_context = key,grade
    return grade
