"""Observe native route inputs without changing route state or returned controls."""
import json

def record(agent,pos,R,next_wp,next_cmd,index):
 scene=getattr(agent,'_gho_scene',None)
 if scene is None or scene.family!='RTV':return
 route=agent._route_planner.route[index]
 path=scene.folder/(scene.prefix+'_native_route.json')
 if not path.exists():
  path.write_text(json.dumps([dict(position=p.tolist(),command=int(c.value)) for p,c in route],indent=2))
 local=R.T.dot(next_wp-pos)
 row=dict(step=agent.step,position=pos.tolist(),target=next_wp.tolist(),local_target=local.tolist(),command=int(next_cmd.value),remaining=len(route),scope='GNSS route input observer only; no route mutation')
 with (scene.folder/(scene.prefix+'_route_targets.jsonl')).open('a') as f:f.write(json.dumps(row)+'\n')
