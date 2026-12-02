"""Read-only geometric evidence; never claims physical conflict or legal approval."""
import math


def point(tf):
    return dict(x=tf.location.x,y=tf.location.y,z=tf.location.z,yaw=tf.rotation.yaw)


def distance(a,b):
    return math.hypot(a['x']-b['x'],a['y']-b['y'])


def yaw_difference(a,b):
    return (a-b+180)%360-180


def cross(a,b):return a[0]*b[1]-a[1]*b[0]


def intersections(a,b):
    found=[]
    for i,(p,q) in enumerate(zip(a,a[1:])):
        u=(q['x']-p['x'],q['y']-p['y'])
        for j,(r,s) in enumerate(zip(b,b[1:])):
            v=(s['x']-r['x'],s['y']-r['y']);den=cross(u,v)
            if abs(den)<1e-8:continue
            w=(r['x']-p['x'],r['y']-p['y']);t=cross(w,v)/den;k=cross(w,u)/den
            if 0<=t<=1 and 0<=k<=1:
                found.append(dict(ego_segment=i,target_segment=j,x=p['x']+t*u[0],y=p['y']+t*u[1]))
    return found


def advance(wp,meters,backward=False):
    """No arbitrary branch: ambiguous topology must be reviewed."""
    walked=0.;points=[wp]
    while walked<meters:
        ds=min(1.,meters-walked)
        choices=wp.previous(ds) if backward else wp.next(ds)
        same=[x for x in choices if (x.road_id,x.section_id,x.lane_id)==(wp.road_id,wp.section_id,wp.lane_id)]
        if len(same)==1:nxt=same[0]
        elif len(choices)==1:nxt=choices[0]
        else:return points,'BRANCH_OR_END'
        points.append(nxt);wp=nxt;walked+=ds
    return points,'COMPLETE'
