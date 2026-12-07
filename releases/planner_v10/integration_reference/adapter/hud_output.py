"""Same-frame display observations, made after the applied decision."""
import json
import os
from pathlib import Path

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from bev.monitor import capture
from bev.actor_presence import capture as capture_scene_presence
from bev.leaderboard_view import active_field


def publish(agent):
    world = CarlaDataProvider.get_world()
    snapshot = world.get_snapshot()
    ego = CarlaDataProvider.get_hero_actor(hero_id=0)
    velocity = snapshot.find(ego.id).get_velocity()
    levels = getattr(agent.infer,'last_trust_risk_level',[])
    value = int(levels[0]) if levels else -1
    enabled = os.environ.get('TRUSTRISK_FIELD_PLANNER')=='1'
    field = active_field(agent,snapshot,ego) if enabled else None
    if field is not None:
        anchor = agent._l2_field_session.pending.get('low_lidar')
        if anchor and field['step'] == agent._l2_field_session.pending['step']:
            field.update(origin=anchor['field_origin'], basis=anchor['field_basis'])
    plan = getattr(agent,'_hud_world_plan',[])
    managers = getattr(agent.infer,'trust_risk_decision',[])
    manager = managers[0] if managers else None
    result = getattr(manager,'_last_result',None)
    if result is not None and result is not getattr(agent,'_hud_last_result',None):
        plan = []
        import carla
        pose = snapshot.find(ego.id).get_transform()
        for right,forward in result.selected.waypoints:
            point = pose.transform(carla.Location(x=float(forward),y=float(right)))
            plan.append([point.x,point.y])
        agent._hud_world_plan = plan
        agent._hud_last_result = result
    if manager is None and getattr(agent.infer,'_video_last_waypoints',None):
        import carla
        pose=snapshot.find(ego.id).get_transform()
        plan=[]
        for right,negative_forward in agent.infer._video_last_waypoints:
            point=pose.transform(carla.Location(x=-float(negative_forward),y=float(right)))
            plan.append([point.x,point.y])
    scene = capture(world,snapshot,ego.id)
    # Evaluation keeps its unfiltered raw scene. This independent sidecar is
    # used only to draw physically present world bodies in the BEV display.
    presence = capture_scene_presence(world,snapshot,
        [body[0] for body in scene[6]] if scene is not None else [])
    row = dict(frame=snapshot.frame,level=value if value in (0,1,2,3) else None,
        trustrisk_enabled=bool(agent.infer.trust_risk_enabled),
        riskfield_enabled=enabled,riskfield_active=field is not None,
        method=os.environ.get('DIVERSITY_METHOD','M2'),step=agent.step,
        speed_mps=float((velocity.x**2+velocity.y**2+velocity.z**2)**.5),
        scene=scene,scene_presence=presence,risk=field,plan=plan,
        temporal_state=getattr(result,'temporal_state',None))
    with (Path(os.environ['DIVERSITY_TRIAL'])/'decision_hud.jsonl').open('a') as stream:
        stream.write(json.dumps(row,default=lambda value:value.tolist())+'\n')
