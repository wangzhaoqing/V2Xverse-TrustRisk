"""Pure-Python sampled BEV geometry; no controller imports."""
import math

def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def hull(points):
 p=sorted(set(points))
 if len(p)<3:return p
 def half(seq):
  out=[]
  for q in seq:
   while len(out)>1 and cross(out[-2],out[-1],q)<=0:out.pop()
   out.append(q)
  return out
 return half(p)[:-1]+half(p[::-1])[:-1]
def area(p):return abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(p,p[1:]+p[:1])))*.5 if len(p)>2 else 0.
def bbox(p):return (min(q[0] for q in p),min(q[1] for q in p),max(q[0] for q in p),max(q[1] for q in p))
def boxhit(a,b):return a[0]<=b[2] and b[0]<=a[2] and a[1]<=b[3] and b[1]<=a[3]
def clip(subject,window):
 out=list(subject)
 for a,b in zip(window,window[1:]+window[:1]):
  old=out;out=[]
  if not old:break
  s=old[-1];ds=cross(a,b,s)
  for e in old:
   de=cross(a,b,e)
   if (de>=-1e-9)!=(ds>=-1e-9):
    u=ds/(ds-de);out.append((s[0]+u*(e[0]-s[0]),s[1]+u*(e[1]-s[1])))
   if de>=-1e-9:out.append(e)
   s=e;ds=de
 return out

def corners(s):
 a=math.radians(s['yaw']);c=math.cos(a);z=math.sin(a)
 return [(s['x']+u*c-v*z,s['y']+u*z+v*c) for u,v in [(-s['ex'],-s['ey']),(s['ex'],-s['ey']),(s['ex'],s['ey']),(-s['ex'],s['ey'])]]
def touches(a,b):
 if not boxhit(bbox(a),bbox(b)):return False
 for p in (a,b):
  for x,y in zip(p,p[1:]+p[:1]):
   axis=(-(y[1]-x[1]),y[0]-x[0]);pa=[q[0]*axis[0]+q[1]*axis[1] for q in a];pb=[q[0]*axis[0]+q[1]*axis[1] for q in b]
   if max(pa)<min(pb)-1e-9 or max(pb)<min(pa)-1e-9:return False
 return True

def conflict_zone(case,ego,target):
 def swept(path,state):
  shapes=[corners(dict(q,ex=state['ex'],ey=state['ey'])) for q in path]
  return [hull(a+b) for a,b in zip(shapes,shapes[1:])]
 aa=[(p,bbox(p)) for p in swept(case['ego_path'],ego)];bb=[(p,bbox(p)) for p in swept(case['target_path'],target)];out=[]
 for a,ab in aa:
  for b,bbx in bb:
   if boxhit(ab,bbx):
    p=clip(a,b)
    if area(p)>1e-7:out.append((p,bbox(p)))
 return out

def occupied(state,zone):
 p=corners(state);b=bbox(p)
 return any(boxhit(b,qb) and touches(p,q) for q,qb in zone)

def separation(a,b):
 pa=corners(a);pb=corners(b)
 if touches(pa,pb):return 0.
 def dist(p,a,b):
  x=b[0]-a[0];y=b[1]-a[1];den=x*x+y*y;u=max(0.,min(1.,((p[0]-a[0])*x+(p[1]-a[1])*y)/den)) if den else 0.
  return math.hypot(p[0]-a[0]-u*x,p[1]-a[1]-u*y)
 return min(dist(p,x,y) for first,second in [(pa,pb),(pb,pa)] for p in first for x,y in zip(second,second[1:]+second[:1]))
