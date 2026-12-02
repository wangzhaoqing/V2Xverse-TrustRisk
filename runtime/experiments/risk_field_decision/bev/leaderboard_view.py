"""Display adapter for the staged TrustRisk agent, called within its original tick."""
import math

import carla
from .display_process import DisplayProcess


def save_selection(agent,ego,result):
    if ego is None:
        return
    critical = result.baseline_metrics.critical_actor
    agent._bev_decision = (agent.step,ego,result.planner_dt,
                           critical if result.level>0 else None)
    agent._bev_status = dict(level=int(result.level), decision_step=int(agent.step),
                            decision_frame=int(ego.get_world().get_snapshot().frame))


def status_packet(agent, snapshot, ego_id):
    """Held final decision plus measured speed from this displayed world frame."""
    hero = snapshot.find(ego_id)
    if hero is None:
        return None
    velocity = hero.get_velocity()
    decision = getattr(agent, '_bev_status', None)
    valid = decision is not None and decision['decision_frame'] <= snapshot.frame
    return dict(level=decision['level'] if valid else None,
                decision_step=decision['decision_step'] if valid else None,
                decision_frame=decision['decision_frame'] if valid else None,
                speed_mps=math.sqrt(velocity.x**2+velocity.y**2+velocity.z**2))


def save_controller_plan(agent,waypoints):
    data = getattr(agent,'_bev_decision',None)
    if not data or data[0]!=agent.step:
        return
    _,ego,dt,critical = data
    snapshot = ego.get_world().get_snapshot()
    item = snapshot.find(ego.id)
    if item is None:
        return
    pose = item.get_transform()
    def world_xy(right,forward):
        loc = pose.transform(carla.Location(x=float(forward),y=float(right)))
        return loc.x,loc.y
    # Frozen controller convention is (right, negative forward).
    path = [world_xy(right,-forward) for right,forward in waypoints]
    key_ids = []
    if critical and critical.actor_id is not None and all(math.isfinite(v) for v in (
            critical.current_right,critical.current_forward)):
        x,y = world_xy(critical.current_right,critical.current_forward)
        # Tracker IDs and simulator actor IDs are separate namespaces. Match a
        # selected track only when precisely one compatible footprint contains it.
        pattern = 'walker.pedestrian.*' if critical.actor_type=='pedestrian' else 'vehicle.*'
        for actor in ego.get_world().get_actors().filter(pattern):
            state = snapshot.find(actor.id)
            if state is None or actor.id==ego.id:
                continue
            transform = state.get_transform()
            center = transform.transform(actor.bounding_box.location)
            if actor.bounding_box.contains(carla.Location(x=x,y=y,z=center.z), transform):
                key_ids.append(actor.id)
    agent._bev_plan = (ego.id,snapshot.timestamp.elapsed_seconds+len(path)*dt,path,
                       key_ids if len(key_ids)==1 else [])


def active_field(agent,snapshot,ego):
    session = getattr(agent,'_l2_field_session',None)
    row = getattr(session,'pending',None)
    if not row or not row['field_built'] or row['level']!=2 or row['gate']=='invalid_forecast':
        return None
    frame = getattr(session,'world_frame',None)
    if frame == snapshot.frame and row['step']==agent.step:
        item = snapshot.find(ego.id)
        if item is None:
            return None
        pose = item.get_transform()
        right,forward = pose.get_right_vector(),pose.get_forward_vector()
        agent._bev_field = dict(frame=frame,step=row['step'],ego=ego.id,
            selected=row['gate']=='selected',
            expires=snapshot.timestamp.elapsed_seconds+session.manager.decision_dt,
            origin=(pose.location.x,pose.location.y),basis=((right.x,forward.x),(right.y,forward.y)),
            tracks=row['tracks'],dt=row['dt'],horizon=row['horizon'])
    packet = getattr(agent,'_bev_field',None)
    if (packet and packet['frame']==frame and packet['step']==row['step'] and packet['ego']==ego.id
            and snapshot.timestamp.elapsed_seconds<packet['expires']-1e-6):
        return packet
    return None


def install(manager_type,wrapper_type,provider):
    original_load = manager_type.load_scenario
    original_call = wrapper_type.__call__
    original_stop = manager_type.stop_scenario
    monitor = None

    def load(manager,*args,**kwargs):
        nonlocal monitor
        result = original_load(manager,*args,**kwargs)
        monitor = DisplayProcess(provider.get_world())
        return result

    def act(wrapper,*args,**kwargs):
        controls = original_call(wrapper,*args,**kwargs)
        ego = provider.get_hero_actor(hero_id=0)
        if monitor and not monitor.closed and ego is not None:
            snapshot = monitor.world.get_snapshot()
            plan = getattr(wrapper._agent,'_bev_plan',None)
            risk = active_field(wrapper._agent,snapshot,ego)
            status = status_packet(wrapper._agent,snapshot,ego.id)
            if status is not None:
                status['riskfield_enabled'] = getattr(wrapper._agent,'_l2_field_session',None) is not None
                status['riskfield_active'] = risk is not None
            if plan and plan[0]==ego.id and snapshot.timestamp.elapsed_seconds<=plan[1]:
                monitor.render(snapshot,ego.id,plan[2],plan[3],risk,status)
            else:
                monitor.render(snapshot,ego.id,risk=risk,status=status)
        return controls

    def stop(manager,*args,**kwargs):
        if monitor:
            monitor.close()
        return original_stop(manager,*args,**kwargs)
    manager_type.load_scenario = load
    wrapper_type.__call__ = act
    manager_type.stop_scenario = stop
