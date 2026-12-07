"""Bounded forward SE(2) search over public road and observed slow occupancy.

Research proposal only. Not a dynamic collision certificate or scenario policy.
The vehicle's heading and full dimensions enter every expanded spatial edge.
"""
import heapq
import math
import time
import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt


def search(problem, max_nodes=6000):
    started=time.perf_counter();road=problem.road
    grid=road.grid[0,0].cpu().numpy();origin=road.origin.cpu().numpy()
    position=road.position.cpu().numpy();basis=road.basis.cpu().numpy()
    outside_distance=.5*distance_transform_edt(grid<=0.)
    field=problem.static_preview.field;ego_l,ego_w=field.extent
    if field.tracks:
        obs=field.xy[:,0].cpu().numpy();sizes=field.size[:,0].cpu().numpy()
        oyaw=field.yaw.cpu().numpy();sig=field.sigma[:,0].cpu().numpy()
        ceiling=field.ceiling.cpu().numpy();weight=field.weight.cpu().numpy()
    else:obs=np.empty((0,2));oyaw=np.empty(0)
    def evaluate(poses):
        world=poses[:,:2]@basis.T+position;coords=(world-origin)*2.
        cover=map_coordinates(grid,[coords[:,1],coords[:,0]],order=1,mode='constant',cval=0.)
        deviation=map_coordinates(outside_distance,[coords[:,1],coords[:,0]],order=1,mode='constant',cval=96.)
        map_cost=12.*deviation**2
        if not len(obs):return np.ones(len(poses),dtype=bool),map_cost
        dx=poses[None,:,0]-obs[:,None,0];dy=poses[None,:,1]-obs[:,None,1]
        theta=poses[None,:,2];yaw=oyaw[:,None];cs=np.abs(np.cos(theta-yaw));sn=np.abs(np.sin(theta-yaw))
        length,width=sizes[:,0,None],sizes[:,1,None]
        gaps=np.maximum.reduce([np.abs(dx*np.sin(yaw)+dy*np.cos(yaw))-length-ego_l*cs-ego_w*sn,
            np.abs(dx*np.cos(yaw)-dy*np.sin(yaw))-width-ego_w*cs-ego_l*sn,
            np.abs(dx*np.sin(theta)+dy*np.cos(theta))-ego_l-length*cs-width*sn,
            np.abs(dx*np.cos(theta)-dy*np.sin(theta))-ego_w-width*cs-length*sn])
        risks=ceiling[:,None]*np.where(gaps<=0.,1.,weight[:,None]*np.exp(-.5*(np.maximum(gaps,0.)/np.maximum(sig[:,None],1e-6))**2))
        return ~np.any((gaps<=0.)&(ceiling[:,None]>=1.-1e-6),axis=0),risks.max(0)+map_cost
    reference=problem.reference.cpu().numpy();arc=problem.arc.cpu().numpy()
    goal_s=min(float(arc[-1]),problem.origin_station+28.)
    goal=np.array([np.interp(goal_s,arc,reference[:,k]) for k in (0,1)])
    idx=min(len(reference)-2,max(0,int(np.searchsorted(arc,goal_s)-1)))
    tangent=reference[idx+1]-reference[idx];goal_heading=math.atan2(tangent[0],tangent[1])
    destination = getattr(problem, 'destination', None)
    if destination is not None:
        goal = np.asarray(destination, dtype=float)
        goal_heading = problem.destination_heading
    max_curvature=min(.25,math.tan(problem.maximum*.8)/problem.wheelbase)
    controls=np.linspace(-max_curvature,max_curvature,7);start=(0.,0.,0.,float(problem.initial_curvature))
    def key(state):return (round(state[0]/.5),round(state[1]/.5),round(state[2]/(math.pi/18))%36,int(np.argmin(abs(controls-state[3]))))
    def heuristic(state):
        distance=float(np.linalg.norm(np.asarray(state[:2])-goal));angle=abs(math.atan2(math.sin(state[2]-goal_heading),math.cos(state[2]-goal_heading)))
        return distance+min(3.,4./max(1.,distance))*angle
    states=[start];parents=[None];edge_paths=[None];g=[0.];best={key(start):0.};queue=[(1.5*heuristic(start),0)]
    expanded=0;rejections=0;found=None;connection=None;nearest=(float('inf'),0)
    while queue and expanded<max_nodes:
        _,node=heapq.heappop(queue);state=states[node]
        if g[node]>best.get(key(state),float('inf'))+1e-8:continue
        expanded+=1;distance=float(np.linalg.norm(np.asarray(state[:2])-goal))
        if distance<nearest[0]:nearest=(distance,node)
        angle=abs(math.atan2(math.sin(state[2]-goal_heading),math.cos(state[2]-goal_heading)))
        # The destination is a stopping position, not a mandatory final yaw.
        # Road heading remains preferred by edge/heuristic costs and the MPPI
        # objective; an exact yaw must not make positional arrival unreachable.
        if distance<1.25 and (destination is not None or angle<math.radians(20.)):
            found=node;break
        if distance<12. and expanded%5==0:
            # Analytic pose connection avoids losing a narrow final alignment
            # solely to lattice binning. It must pass the same spatial tests.
            q0=np.asarray(state[:2]);q3=goal
            q1=q0+distance/3.*np.array([math.sin(state[2]),math.cos(state[2])])
            q2=q3-distance/3.*np.array([math.sin(goal_heading),math.cos(goal_heading)])
            u=np.linspace(0.,1.,max(12,int(distance/.1)+1))[:,None];v=1.-u
            xy=v**3*q0+3*v*v*u*q1+3*v*u*u*q2+u**3*q3
            first=3*(v*v*(q1-q0)+2*v*u*(q2-q1)+u*u*(q3-q2))
            second=6*(v*(q2-2*q1+q0)+u*(q3-2*q2+q1))
            curvature=np.abs(first[:,0]*second[:,1]-first[:,1]*second[:,0])/np.maximum(np.linalg.norm(first,axis=1)**3,1e-9)
            tail=np.c_[xy,np.arctan2(first[:,0],first[:,1])]
            valid_tail,tail_cost=evaluate(tail)
            if max(curvature)<=max_curvature and valid_tail.all():
                # A pose connector must pay the same road/occupancy cost as
                # lattice edges; first geometric feasibility is not enough.
                lengths=np.linalg.norm(np.diff(tail[:,:2],axis=0),axis=1)
                cost=g[node]+float(np.sum(lengths*(1.+.35*tail_cost[1:])))
                end=(float(goal[0]),float(goal[1]),float(goal_heading),float(state[3]))
                child_key=key(end)
                if cost<best.get(child_key,float('inf')):
                    best[child_key]=cost;idx=len(states)
                    states.append(end);parents.append(node);edge_paths.append(tail[1:]);g.append(cost)
                    heapq.heappush(queue,(cost,idx))
        # Arc integration has bounded curvature and gradual spatial steering.
        poses=np.zeros((7,6,3));x=np.full(7,state[0]);y=np.full(7,state[1]);theta=np.full(7,state[2]);old=np.full(7,state[3])
        for k in range(6):
            curvature=old+(controls-old)*min(1.,(k+1)/3.)
            after=theta+.2*curvature;mid=.5*(theta+after)
            x=x+.2*np.sin(mid);y=y+.2*np.cos(mid);theta=after;poses[:,k]=np.c_[x,y,theta]
        valid,risk=evaluate(poses.reshape(-1,3));valid=valid.reshape(7,6).all(1);risk=risk.reshape(7,6)
        for j,curvature in enumerate(controls):
            if not valid[j]:rejections+=1;continue
            child=(*poses[j,-1],float(curvature));k=key(child)
            cost=g[node]+1.2*(1.+.35*float(risk[j].mean()))+.4*abs(curvature-state[3])
            if cost>=best.get(k,float('inf')):continue
            best[k]=cost;idx=len(states);states.append(child);parents.append(node);edge_paths.append(poses[j]);g.append(cost);heapq.heappush(queue,(cost+1.5*heuristic(child),idx))
    nearest_path=[];idx=nearest[1]
    while parents[idx] is not None:nearest_path.append(edge_paths[idx]);idx=parents[idx]
    nearest_path=np.vstack([np.array([[0.,0.,0.]]),*nearest_path[::-1]])
    path=None
    if found is not None:
        pieces=[];idx=found
        while parents[idx] is not None:pieces.append(edge_paths[idx]);idx=parents[idx]
        path=np.vstack([np.array([[0.,0.,0.]]),*pieces[::-1]])
        if connection is not None:path=np.vstack((path,connection))
    return dict(found=path is not None,path=path.tolist() if path is not None else None,goal=goal.tolist(),goal_heading=goal_heading,
        searched_nodes=expanded,nearest_goal_distance=nearest[0],rejected_edges=rejections,elapsed_ms=1000.*(time.perf_counter()-started),
        nearest_path=nearest_path.tolist(),road_grid=grid.tolist(),road_origin=origin.tolist(),world_position=position.tolist(),world_basis=basis.tolist(),static_observed_tracks=field.tracks,maximum_curvature=max_curvature,full_body_extent=[ego_l,ego_w],
        goal_source=('published_destination' if destination is not None else '28m_public_route_horizon'),
        scope='observed-body spatial search with public-road distance cost; no hard map-wall or native-success claim')
