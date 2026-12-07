"""Official MPPI control-rollout proposals with the common native tracker.

The optimizer samples a 15 x 2 steering/longitudinal control sequence on GPU.
Its path and speed programme enter the common actual geometric controller,
nominal response model, route centers and observed-body contact selector.
This is a CARLA adaptation with shared tracking, not an unchanged-paper or
original-benchmark reproduction. No scene identity or actor truth is read.
"""
import math
import time

import numpy as np
import torch

from .mppi_official import MPPI

SAMPLES = 512
HORIZON = 15
DT = .2
SEED = 2000


class TensorField:
    """Batched nominal body risk for optimization; CPU hard checks remain."""
    def __init__(self, field, extent, device):
        self.extent = extent
        self.dt = field.dt
        self.device = device
        self.tracks = len(field.tracks)
        self.dtype = torch.float32
        def array(value):
            return torch.as_tensor(np.asarray(value),device=device,dtype=self.dtype)
        from .forecast_layers import maximum as risk_maximum
        from .prediction_support import size_knots
        self.xy = array([t['xy'] for t in field.tracks]) if self.tracks else None
        if not self.tracks:return
        self.size = array([size_knots(t) if t.get('extent_knots') is not None
            else np.tile(t['extent'],(len(t['xy']),1)) for t in field.tracks])
        self.sigma = array([t['sigma'] for t in field.tracks])
        self.yaw = array([t['yaw'] for t in field.tracks])
        self.weight = array([.5+.5*t['confidence'] for t in field.tracks])
        self.ceiling = array([risk_maximum(t) for t in field.tracks])

    def query(self, poses, times):
        if not self.tracks:return torch.zeros(poses.shape[:-1],device=self.device)
        shape = poses.shape[:-1]
        value = poses.reshape(-1,3)
        times = times.expand(shape).reshape(-1)
        coordinate = torch.clamp(times/self.dt,0.,self.xy.shape[1]-1.)
        low = coordinate.long()
        high = torch.clamp(low+1,max=self.xy.shape[1]-1)
        weight = coordinate-low
        xy = self.xy[:,low]+weight[None,:,None]*(self.xy[:,high]-self.xy[:,low])
        size = self.size[:,low]+weight[None,:,None]*(self.size[:,high]-self.size[:,low])
        sigma = self.sigma[:,low]+weight[None,:]*(self.sigma[:,high]-self.sigma[:,low])
        dx,dy = value[None,:,0]-xy[:,:,0],value[None,:,1]-xy[:,:,1]
        angle = value[None,:,2]
        yaw = self.yaw[:,None]
        cosine,sine = torch.abs(torch.cos(angle-yaw)),torch.abs(torch.sin(angle-yaw))
        length,width = self.extent
        l_obj,w_obj = size[:,:,0],size[:,:,1]
        gaps = torch.stack((
            torch.abs(dx*torch.sin(yaw)+dy*torch.cos(yaw))-l_obj-length*cosine-width*sine,
            torch.abs(dx*torch.cos(yaw)-dy*torch.sin(yaw))-w_obj-width*cosine-length*sine,
            torch.abs(dx*torch.sin(angle)+dy*torch.cos(angle))-length-l_obj*cosine-w_obj*sine,
            torch.abs(dx*torch.cos(angle)-dy*torch.sin(angle))-width-w_obj*cosine-l_obj*sine))
        gap = gaps.max(dim=0)[0]
        tail = self.weight[:,None]*torch.exp(-.5*(torch.clamp(gap,min=0.)/torch.clamp(sigma,min=1e-6))**2)
        risk = self.ceiling[:,None]*torch.where(gap<=0.,torch.ones_like(tail),tail)
        return risk.max(dim=0)[0].reshape(shape)


class RoadPreference:
    """Cached public-map grid for proposal scoring, not safety admission."""
    def __init__(self,session,device):
        surface = session._round_road_surface
        pose = session.manager._current_ego_actor.get_transform()
        nearest = surface.route_cursor.match['segment_index']
        low,high = max(0,nearest-10),min(len(surface.route),nearest+61)
        topology = surface.corridor.context['topology']
        ids = {i for i,a in enumerate(topology['anchors']) if low<=a['route_index']<high}
        allowed = {(a['road_id'],a['section_index'],a['lane_id']) for i,a in enumerate(topology['anchors']) if i in ids}
        allowed.update((e['road_id'],e['section_index'],e['to_lane_id']) for e in topology['lateral_edges']
            if e['allowed'] and e['anchor_index'] in ids)
        tile = (math.floor(pose.location.x/16.),math.floor(pose.location.y/16.))
        key = (tile,tuple(sorted(allowed)),round(pose.location.z/.5),str(device))
        cache = getattr(surface,'_optimizer_road_tiles',None)
        if cache is None:cache={};surface._optimizer_road_tiles=cache
        value = cache.get(key)
        if value is None:
            from scipy.ndimage import distance_transform_edt
            origin = np.asarray(tile)*16.-32.
            axes = [origin[i]+np.arange(129)*.5 for i in (0,1)]
            x,y = np.meshgrid(*axes)
            world = np.c_[x.reshape(-1),y.reshape(-1)]
            window = surface.route[low:high]
            points = np.vstack(([pose.location.x,pose.location.y],world))
            segment = np.diff(window,axis=0)
            length2 = np.sum(segment[:,:2]**2,axis=1)
            fraction = np.clip(np.sum((points[:,None,:]-window[None,:-1,:2])*segment[None,:,:2],axis=-1)
                /np.maximum(length2,1e-10),0.,1.)
            projection = window[None,:-1,:2]+fraction[:,:,None]*segment[None,:,:2]
            chosen = np.argmin(np.linalg.norm(projection-points[:,None,:],axis=-1),axis=1)
            z = window[chosen,2]+fraction[np.arange(len(points)),chosen]*segment[chosen,2]
            z += pose.location.z-z[0]
            grid = surface.coverage(world,z[1:],allowed).reshape(129,129).astype(np.float32)
            clearance=.5*(distance_transform_edt(grid>0.)-distance_transform_edt(grid==0.))
            value = (origin,torch.as_tensor(grid,device=device)[None,None],
                torch.as_tensor(clearance,device=device,dtype=torch.float32)[None,None])
            cache[key]=value
        self.origin = torch.as_tensor(value[0],device=device,dtype=torch.float32)
        self.grid = value[1]
        self.clearance = value[2]
        self.position = torch.as_tensor([pose.location.x,pose.location.y],device=device,dtype=torch.float32)
        forward,right = pose.get_forward_vector(),pose.get_right_vector()
        self.basis = torch.as_tensor([[right.x,forward.x],[right.y,forward.y]],device=device,dtype=torch.float32)
        self.extent = session._effective_extent

    def cost(self,poses):
        samples=[]
        # Body-map overhang is not a collision. The directed route center
        # and observed-body contact are handled once by the shared selector.
        for r,f in [(0.,0.)]:
            x = poses[...,0]+r*torch.cos(poses[...,2])+f*torch.sin(poses[...,2])
            y = poses[...,1]+f*torch.cos(poses[...,2])-r*torch.sin(poses[...,2])
            samples.append(torch.stack((x,y),dim=-1))
        local = torch.stack(samples,dim=-2)
        world = local.matmul(self.basis.T)+self.position
        normalized = 2.*(world-self.origin)/64.-1.
        query = normalized.reshape(1,-1,1,2)
        covered = torch.nn.functional.grid_sample(self.grid,query,mode='bilinear',
            padding_mode='zeros',align_corners=True).reshape(local.shape[:-1])
        clearance = torch.nn.functional.grid_sample(self.clearance,query,mode='bilinear',
            padding_mode='zeros',align_corners=True).reshape(local.shape[:-1])
        boundary=torch.exp(-torch.clamp(clearance-.25,min=0.)/.4)
        return 4.*(1.-covered).mean(dim=(-1,-2))+.05*boundary.amax(dim=(-1,-2))


class NoDuplicateMapCost:
    def cost(self, poses):
        return torch.zeros(poses.shape[:-2],device=poses.device,dtype=poses.dtype)


class Problem:
    def __init__(self, session, reference, field, cap, shifts,device=None,proposal_road=True):
        self.session = session
        self.device = torch.device(device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float32
        self.field = TensorField(field,session._effective_extent,self.device)
        self.road = getattr(self, "ROAD_CLASS", RoadPreference)(session,self.device) if proposal_road else NoDuplicateMapCost()
        self.reference = self.tensor(reference)
        self.delta = self.reference[1:]-self.reference[:-1]
        self.length = torch.norm(self.delta,dim=1).clamp(min=1e-6)
        self.arc = torch.cat((self.tensor([0.]),torch.cumsum(self.length,dim=0)))
        source=np.asarray(reference,dtype=float)
        delta=np.diff(source,axis=0)
        fraction=np.clip(np.sum(-source[:-1]*delta,axis=1)/np.sum(delta*delta,axis=1),0.,1.)
        fraction[0]=min(1.,float(-source[0]@delta[0]/(delta[0]@delta[0])))
        projection=source[:-1]+fraction[:,None]*delta
        i=int(np.argmin(np.sum(projection*projection,axis=1)))
        self.origin_station=float(np.r_[0.,np.cumsum(np.linalg.norm(delta,axis=1))][i]+fraction[i]*np.linalg.norm(delta[i]))
        self.cap = float(cap)
        self.lateral_limit = max(2.,max(abs(float(v)) for v in shifts))
        self.lateral_bounds = (float(min(shifts)), float(max(shifts)))
        self.roi = self.tensor(session.frame['roi_bounds'])
        physics = session.manager._progressive_execution_physics
        self.wheelbase,self.maximum = float(physics[0]),float(physics[1])
        self.curve = self.tensor(physics[2])
        self.curve_min = float(physics[2][0][0]) if physics[2] else 0.
        self.curve_max = float(physics[2][-1][0]) if physics[2] else 0.
        from . import lattice
        self.initial_curvature = float(lattice._current_curvature(session.manager))
        previous = session._previous_held_control
        self.previous_channels=self.tensor([previous['steer'],previous['throttle'],previous['brake']])
        self.initial = self.tensor([0.,0.,0.,max(0.,session.manager._current_ego_speed),
            self.initial_curvature,previous['steer'],previous['throttle']-previous['brake'],0.])
        from .static_preview import StaticPreview
        self.static_preview = StaticPreview(self, field)

    def tensor(self,value):
        return torch.as_tensor(np.asarray(value),device=self.device,dtype=self.dtype)

    def steering_scale(self, speed):
        if len(self.curve)==0:return torch.ones_like(speed)
        value = torch.clamp(speed*3.6,self.curve_min,self.curve_max)
        low = torch.clamp(torch.bucketize(value.contiguous(),self.curve[:,0])-1,0,len(self.curve)-2)
        a,b = self.curve[low],self.curve[low+1]
        return a[...,1]+(value-a[...,0])/(b[...,0]-a[...,0])*(b[...,1]-a[...,1])

    def substep(self, state, action, first=False):
        steer = state[...,5] if first else action[...,0]
        longitudinal = state[...,6] if first else action[...,1]
        desired = torch.tan(steer*self.maximum*self.steering_scale(state[...,3]))/self.wheelbase
        curvature = state[...,4]+.25*(desired-state[...,4])
        acceleration = 4.*torch.clamp(longitudinal,min=0.)-8.*torch.clamp(-longitudinal,min=0.)
        speed = torch.clamp(state[...,3]+.05*acceleration,min=0.,max=8.)
        mean_speed = .5*(state[...,3]+speed)
        heading = state[...,2]+.05*mean_speed*curvature
        middle = .5*(state[...,2]+heading)
        return torch.stack((state[...,0]+.05*mean_speed*torch.sin(middle),
            state[...,1]+.05*mean_speed*torch.cos(middle),heading,speed,curvature,
            action[...,0],action[...,1],state[...,7]+.05),dim=-1)

    def dynamics(self,state,action):
        action = self.feedback_action(state,action)
        for n in range(4):state = self.substep(state,action,first=n==0)
        return state

    def feedback_action(self,state,action):
        # The sampled longitudinal input parameterizes a speed request. Its
        # actual channels include the same standstill target and deadband as
        # the common controller; small targets cannot imply phantom motion.
        from .execution_control import DEFAULT_LIMITS,NATIVE_COMMAND_POSTPROCESS
        target = torch.clamp(state[...,3]+DT*8.*action[...,1],0.,self.cap)
        error = target-state[...,3]
        throttle = torch.clamp(error/(DEFAULT_LIMITS['throttle_acceleration_upper_mps2']*DT),
            0.,DEFAULT_LIMITS['max_throttle'])
        deceleration = torch.clamp(-error/DT,0.,DEFAULT_LIMITS['maximum_deceleration_mps2'])
        brake = deceleration/DEFAULT_LIMITS['brake_deceleration_nominal_mps2']
        brake = torch.where(target<.1,torch.ones_like(brake),brake)
        throttle = torch.where(target<.1,torch.zeros_like(throttle),throttle)
        brake = torch.where(brake<NATIVE_COMMAND_POSTPROCESS['brake_deadband'],torch.zeros_like(brake),brake)
        throttle = torch.where(brake>NATIVE_COMMAND_POSTPROCESS['throttle_cutoff'],torch.zeros_like(throttle),throttle)
        return torch.stack((action[...,0],throttle-brake),dim=-1)

    def running_cost(self,state,action):
        return torch.zeros(state.shape[:-1],device=self.device,dtype=self.dtype)

    def terminal_cost(self,states,actions):
        # Library0.6 supplies [rollout-scenario, sample, time, state].
        xy = states[...,:10,:2]
        delta = xy[...,None,:]-self.reference[:-1]
        raw_fraction = (delta*self.delta).sum(-1)/self.length**2
        fraction = torch.cat((torch.clamp(raw_fraction[...,:1],max=1.),torch.clamp(raw_fraction[...,1:],0.,1.)),dim=-1)
        error = delta-fraction[...,None]*self.delta
        distance2,index = (error*error).sum(-1).min(dim=-1)
        station = self.arc[index]+torch.gather(fraction,-1,index[...,None]).squeeze(-1)*self.length[index]-self.origin_station
        risk = self.field.query(states[...,:10,:3],states[...,:10,7])
        mean_progress=(station.sum(-1)-.5*station[...,-1])*.1
        progress = -(station[...,-1]+2.*mean_progress)/(2.*max(1.,self.cap))
        cruise_tracking=((states[...,:10,3]-self.cap)/max(1.,self.cap)).square().mean(-1)
        exposure = .6*risk.mean(-1)+1.2*risk.max(-1)[0]
        lateral = .5*(distance2.mean(-1)+distance2[...,-1])/(3.5**2)
        tangent=self.delta[index]
        desired_heading=torch.atan2(tangent[...,0],tangent[...,1])
        heading=1.-torch.cos(states[...,:10,2]-desired_heading)
        alignment=.25*(heading.mean(-1)+heading[...,-1])
        actual=states[...,:10,5:7]
        throttle=torch.clamp(actual[...,1],min=0.)
        brake=torch.clamp(-actual[...,1],min=0.)
        channels=torch.stack((actual[...,0],throttle,brake),dim=-1)
        earlier=torch.cat((self.previous_channels.expand(channels.shape[:-2]+(1,3)),channels[...,:-1,:]),dim=-2)
        changes=channels-earlier
        continuity=.05*(changes[...,0]**2).mean(-1)+.03*(changes[...,1]**2).mean(-1)+.1*(changes[...,2]**2).mean(-1)
        effort=.02*throttle.mean(-1)
        excessive_lateral = torch.clamp(states[...,:10,3]**2*torch.abs(states[...,:10,4])-4.,min=0.)
        # This is an optimization penalty, never a substitute for final road.
        normal = torch.stack((tangent[...,1],-tangent[...,0]),-1)/self.length[index][...,None]
        chosen_error = torch.gather(error,-2,index[...,None,None].expand(index.shape+(1,2))).squeeze(-2)
        signed_offset = (chosen_error*normal).sum(-1)
        outside_lateral = torch.clamp(self.lateral_bounds[0]-signed_offset,min=0.)+torch.clamp(signed_offset-self.lateral_bounds[1],min=0.)
        route_deviation = 4.*outside_lateral.square().mean(-1)
        outside = torch.clamp(self.roi[0]-xy,min=0.)+torch.clamp(xy-self.roi[1],min=0.)
        unseen_domain = 20.*outside.sum(-1).mean(-1)
        road = self.road.cost(states[...,:10,:3])
        preview = self.static_preview.cost(states[..., 9, :3])
        return progress+cruise_tracking+exposure+lateral+alignment+continuity+effort+excessive_lateral.mean(-1)+route_deviation+unseen_domain+road+preview


def scheduled_progress(prepared,previous):
    """Same declared responses and same feedback law, with planned setpoints."""
    from .command_conditioning import PROFILES,speed_command
    request = prepared['request']
    targets = prepared['future_target_speeds_mps']
    original = {key:float(prepared['result'][key]) for key in ('throttle','brake')}
    history = []
    for throttle_gain,brake_gain,delay in PROFILES:
        speed,distance = max(0.,float(request['ego_speed_mps'])),0.
        commands,values,velocities = [original],[],[]
        for tick in range(40):
            if tick and tick%4==0:
                target = float(targets[min(len(targets)-1,tick//4)])
                commands.append(speed_command(speed,target,request['limits'],request['hold_s']))
            application = tick*.05-delay
            control = previous if application < -1e-8 else commands[min(len(commands)-1,int(max(0.,application)/request['hold_s']+1e-7))]
            acceleration = throttle_gain*control['throttle']-brake_gain*control['brake']
            after = max(0.,speed+.05*acceleration)
            distance += .025*(speed+after)
            speed = after
            values.append(distance);velocities.append(speed)
        history.append((np.asarray(values),np.asarray(velocities)))
    return history


def search(session, reference, shifts, cap, visibility_actor=None, field=None,solver=None):
    from . import fast_round as common
    from .motion_family import geometry_model,candidate as make_candidate
    from .prepared_commands import prepare
    from .command_conditioning import retime
    if field is None:raise ValueError('MPPI requires the same-frame field')
    active = bool(session.frame.get('riskfield_active', False))
    if active and solver is None:
        from .control_coherent import search as guided_search
        yield from guided_search(session, reference, shifts, cap, visibility_actor, field)
        return
    if active and solver is None:
        from .multimodal_field import FieldProblem, solve
        solver = solve
        problem_type = FieldProblem
    else:
        problem_type = Problem
    problem = problem_type(session,reference,field,cap,shifts,device=getattr(solver,'device',None),proposal_road=True)
    begin = time.perf_counter()
    if solver is None:
        from .mppi_route_guides import programmes as route_programmes, costs as route_costs
        guides = route_programmes(problem, reference, shifts)
        covariance = problem.tensor([[.12**2,0.],[0.,.25**2]])
        warm = getattr(session,'_mppi_warm',None)
        if warm is None:
            warm = problem.tensor([[session._previous_held_control['steer'],.65]]*HORIZON)
        if len(guides):
            guide_scores = route_costs(problem, guides)
            guide_indices = torch.unique(torch.cat((torch.argsort(guide_scores)[:12],
                torch.arange(min(2,len(guides)),device=problem.device))))
            guide_options = guides[guide_indices]
            # Choose an initial solution by the same driving objective;
            # retaining guides also avoids averaging away distinct turns.
            shifted = torch.roll(warm, -1, dims=0).clone()
            shifted[-1] = problem.tensor([0.,.5])
            warm_cost = route_costs(problem, shifted[None])[0]
            if guide_scores.min() < warm_cost:
                warm = guides[guide_scores.argmin()]
                shift_warm = False
            else:
                shift_warm = getattr(session,'_mppi_warm',None) is not None
        else:
            guide_options = guides
            shift_warm = getattr(session,'_mppi_warm',None) is not None
        ctrl = MPPI(problem.dynamics,problem.running_cost,8,covariance,
            num_samples=SAMPLES,horizon=HORIZON,device=problem.device,lambda_=.15,
            terminal_state_cost=problem.terminal_cost,U_init=warm,
            u_min=problem.tensor([-1.,-.375]),u_max=problem.tensor([1.,.75]),
            u_init=problem.tensor([0.,.5]),sample_null_action=True)
        devices = [torch.cuda.current_device()] if problem.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices),torch.no_grad():
            torch.manual_seed(SEED+int(session.agent.step))
            ctrl.command(problem.initial,shift_nominal_trajectory=shift_warm)
            ctrl.command(problem.initial,shift_nominal_trajectory=False)
            session._mppi_warm = ctrl.U.detach()
            indices = torch.argsort(ctrl.cost_total)[:8]
            programs = torch.cat((ctrl.U[None],ctrl.perturbed_action[indices],guide_options),dim=0)
        optimizer_receipt = None
    else:
        programs,optimizer_receipt = solver(problem,session)
    with torch.no_grad():
        state = problem.initial.repeat(len(programs),1)
        dense = []
        speeds = []
        for t in range(HORIZON):
            speeds.append(state[:,3].clone())
            actual_action = problem.feedback_action(state,programs[:,t])
            for n in range(4):
                state = problem.substep(state,actual_action,first=n==0)
                dense.append(state.clone())
        paths = torch.stack(dense,dim=1).cpu().numpy()
        speed_start = torch.stack(speeds,dim=1).cpu().numpy()
        controls = programs.cpu().numpy()
    values = []
    fallback_pool = getattr(common,'_cem_brake_pool',None) or getattr(common,'_reference_action_pool',None)
    if fallback_pool is not None:
        fallback = next(fallback_pool(session,reference,shifts,cap),None)
        if fallback is not None and fallback[1].path.name=='common_measured_steering_brake':values.append(fallback)
    rejected = dict(short_geometry=0,kinematics=0,visibility=0,roi=0)
    for index,(path,program,v0) in enumerate(zip(paths,controls,speed_start)):
        raw = path[:,:2]
        length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(np.vstack(([0.,0.],raw)),axis=0),axis=1))]
        if length[-1]<.1:
            rejected['short_geometry']+=1;continue
        # Resolve the body tangent at the actual measured initial curvature.
        k = problem.initial_curvature
        s = np.array([.01,.02])
        prefix = (np.c_[(1.-np.cos(k*s))/k,np.sin(k*s)/k] if abs(k)>1e-8 else np.c_[s*0.,s])
        geometry = np.vstack((prefix,raw[length[1:]>.02]))
        model = geometry_model(session.manager,geometry,common.lattice.L2_MOVING_LATERAL_LIMIT_MPS2)
        if model is None:
            rejected['kinematics']+=1;continue
        model['dynamics_generated']=True
        targets = np.clip(v0[:10]+DT*8.*program[:10,1],0.,min(cap,model['cap']))
        if visibility_actor is not None:
            allowed,visibility = common.visibility_limit(session,visibility_actor,geometry,cap,field)
            targets = np.minimum(targets,allowed)
        else:visibility=None
        value = make_candidate(session.module,model,float(targets[0]))
        value._round_prepared,_ = prepare(session,value,None)
        value._round_prepared['future_target_speeds_mps'] = targets.tolist()
        value = retime(session,value)
        if value is None:
            rejected['kinematics']+=1;continue
        roi = np.asarray(session.frame['roi_bounds'])
        executed = np.vstack([value.waypoints]+list(value.execution_bounds))
        if np.any(executed<roi[0]) or np.any(executed>roi[1]):
            rejected['roi']+=1;continue
        # Compare positions at the same route station. A short MPC horizon
        # must not be charged for the curvature of a much longer reference.
        source = np.vstack(([0.,0.],reference))
        delta = np.diff(source,axis=0)
        fraction = np.clip(np.sum((geometry[-1]-source[:-1])*delta,axis=1)
            /np.maximum(np.sum(delta*delta,axis=1),1e-10),0.,1.)
        error = geometry[-1]-(source[:-1]+fraction[:,None]*delta)
        nearest = int(np.argmin(np.sum(error*error,axis=1)))
        tangent = delta[nearest]/max(1e-8,np.linalg.norm(delta[nearest]))
        goal = float(error[nearest,0]*tangent[1]-error[nearest,1]*tangent[0])
        prefix = optimizer_receipt.get('path_prefix','nmpc_bicycle') if optimizer_receipt else 'official_mppi_bicycle'
        value.path.name = '{}_{}'.format(prefix,index)
        value.path.requested_offset_m = goal
        value.path.transition_m = 0.
        value._round_visibility = visibility
        values.append((goal,value))
    if values:
        traced=np.asarray([[v.waypoints]+list(v.execution_bounds) for _,v in values])
        change=np.diff(traced,axis=2,prepend=np.zeros(traced.shape[:2]+(1,2)))
        headings=np.arctan2(change[...,0],change[...,1])
        for n in range(headings.shape[-1]):
            headings[...,n]=np.where(np.linalg.norm(change[...,n,:],axis=-1)<1e-6,
                headings[...,n-1] if n else 0.,headings[...,n])
        with torch.no_grad():
            road_cost=problem.road.cost(problem.tensor(np.concatenate((traced,headings[...,None]),axis=-1))).max(dim=-1)[0].cpu().numpy()
        for (_,value),cost in zip(values,road_cost):value._optimizer_road_cost=float(cost)
        with torch.no_grad():
            terminal_poses=[]
            for _,value in values:
                motion=np.diff(np.vstack(([0.,0.],value.waypoints)),axis=0)
                moving=np.flatnonzero(np.linalg.norm(motion,axis=1)>.02)
                yaw=float(np.arctan2(motion[moving[-1],0],motion[moving[-1],1])) if len(moving) else 0.
                terminal_poses.append([value.waypoints[-1,0],value.waypoints[-1,1],yaw])
            preview=problem.static_preview.cost(problem.tensor(terminal_poses)).cpu().numpy()
        for (_,value),cost in zip(values,preview):value._static_preview_cost=float(cost)
    session.frame['static_obstacle_preview'] = problem.static_preview.receipt()
    session.frame['trajectory_optimizer'] = dict(method='MPPI_PROGRESS_YIELD_V8',
        official_release='pytorch_mppi0.6.0',device=str(problem.device),samples=SAMPLES,iterations=2,
        control_steps=HORIZON,control_dimensions=2,nominal_rollout_seconds=HORIZON*DT,
        risk_horizon_seconds=2.,support_tail_navigation_only=True,seed=SEED+int(session.agent.step),
        returned_candidates=len(values),proposal_ms=1000.*(time.perf_counter()-begin),rejected=rejected,
        optimized_control_programmes=controls.tolist(),
        route_guides=(dict(generated=len(guides),retained=len(guide_options),
            scope='public-route alternative initial solutions, not extra safety gates') if solver is None else None),
        road_boundary_potential=dict(enabled=True,
            scope='cached public directed-center soft cost during proposal search; existing admission unchanged'),
        optimized_variables=['steering_control_sequence','longitudinal_control_sequence'],
        execution='shared geometric tracker with retained speed setpoints; actual first hold and one nominal50ms contact pass',
        scope='official MPPI optimizer with project vehicle/field/tracker adaptation; no original-paper benchmark claim')
    if optimizer_receipt:
        for key in ('official_release','samples','iterations','seed'):
            session.frame['trajectory_optimizer'].pop(key,None)
        session.frame['trajectory_optimizer'].update(optimizer_receipt)
    for value in values:yield value


def configure(cls):
    from . import fast_round
    from .cem_frenet import offsets
    if fast_round.action_pool is not search:fast_round._reference_action_pool = fast_round.action_pool
    fast_round.action_pool = search
    cls.optimizer_offsets = offsets
    cls.proposal_method = 'MPPI_PROGRESS_YIELD_V8'
