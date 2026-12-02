"""Same-frame display observations, made after the applied decision."""
import json
import os
from pathlib import Path

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from bev.monitor import capture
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
    plan = getattr(agent,'_hud_world_plan',[])
    manager = agent.infer.trust_risk_decision[0]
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
    row = dict(frame=snapshot.frame,level=value if value in (0,1,2,3) else None,
        trustrisk_enabled=bool(agent.infer.trust_risk_enabled),
        riskfield_enabled=enabled,riskfield_active=field is not None,
        method=os.environ.get('DIVERSITY_METHOD','M2'),step=agent.step,
        speed_mps=float((velocity.x**2+velocity.y**2+velocity.z**2)**.5),
        scene=capture(world,snapshot,ego.id),risk=field,plan=plan,
        temporal_state=getattr(result,'temporal_state',None))
    with (Path(os.environ['DIVERSITY_TRIAL'])/'decision_hud.jsonl').open('a') as stream:
        stream.write(json.dumps(row,default=lambda value:value.tolist())+'\n')
