"""Engineering path follower and pure path math; not a evaluated driving method."""
import math
from speed_control import SpeedController


def lengths(path):
    values=[0.]
    for a,b in zip(path,path[1:]):values.append(values[-1]+math.hypot(b['x']-a['x'],b['y']-a['y']))
    return values


def sample(path,arc,s):
    s=max(0.,min(s,arc[-1]))
    for i in range(len(path)-1):
        if arc[i+1]>=s:
            t=(s-arc[i])/max(arc[i+1]-arc[i],1e-9)
            a,b=path[i],path[i+1]
            p={k:a[k]+t*(b[k]-a[k]) for k in ['x','y','z']}
            p['yaw']=math.degrees(math.atan2(b['y']-a['y'],b['x']-a['x']))
            return p
    return dict(path[-1])


def merge_path(ego,adjacent,offset=14.,approach=24.,merge=12.):
    ea,ta=lengths(ego),lengths(adjacent)
    end=min(ea[-1],ta[-1]);start=offset+approach;finish=start+merge
    if end-finish<30:raise ValueError('CUT requires at least 30m post-merge path')
    points=[]
    for n in range(int((end-offset)/.5)+1):
        s=offset+n*.5;e=sample(ego,ea,s);a=sample(adjacent,ta,s)
        u=max(0.,min(1.,(s-start)/merge));blend=10*u**3-15*u**4+6*u**5
        points.append({k:a[k]*(1-blend)+e[k]*blend for k in ['x','y','z']})
    for a,b in zip(points,points[1:]):a['yaw']=math.degrees(math.atan2(b['y']-a['y'],b['x']-a['x']))
    points[-1]['yaw']=points[-2]['yaw']
    return points,dict(initial_center_offset_m=offset,nominal_approach_m=approach,nominal_merge_m=merge,merge_end_ego_s=finish,
                      note='Nominal 12m at 6m/s; actual duration/gap/body occupancy require measured validation')


class Follower:
    def __init__(self,path):
        self.path=path;self.arc=lengths(path);self.index=0;self.servo=SpeedController()
    def locate(self,state):
        best=None
        for i in range(max(0,self.index-2),min(len(self.path)-1,self.index+20)):
            a,b=self.path[i:i+2];dx=b['x']-a['x'];dy=b['y']-a['y'];den=dx*dx+dy*dy
            if den<1e-8:continue
            u=max(0.,min(1.,((state['x']-a['x'])*dx+(state['y']-a['y'])*dy)/den))
            err=math.hypot(state['x']-a['x']-u*dx,state['y']-a['y']-u*dy)
            item=(err,i,self.arc[i]+u*math.sqrt(den))
            if best is None or item[0]<best[0]:best=item
        if best is None:raise RuntimeError('Invalid path projection')
        self.index=best[1]
        return best[2],best[0]
    def command(self,state,target_speed,force_brake=False):
        s,error=self.locate(state);done=s>=self.arc[-1]-1.
        # End-of-path staging, after the conflict exit. Start slowing before
        # reaching the final waypoint rather than braking at speed 1m before it.
        target_speed=min(target_speed,math.sqrt(2.*1.5*max(0.,self.arc[-1]-s-.5)))
        self.effective_speed_command=target_speed
        look=sample(self.path,self.arc,s+max(3.,state['speed']*.8))
        yaw=math.radians(state['yaw']);dx=look['x']-state['x'];dy=look['y']-state['y']
        lateral=-math.sin(yaw)*dx+math.cos(yaw)*dy
        steer=max(-1.,min(1.,math.atan2(2*2.8*lateral,max(dx*dx+dy*dy,.1))/math.radians(35)))
        throttle,brake=self.servo.update(target_speed,state['speed'],braking=force_brake or done)
        return dict(throttle=throttle,brake=brake,steer=steer),s,error,done
