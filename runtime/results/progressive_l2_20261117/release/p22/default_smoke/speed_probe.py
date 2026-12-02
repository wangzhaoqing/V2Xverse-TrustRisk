from bev.leaderboard_view import save_selection, save_controller_plan
"""Observer wrappers: delegate once, return original result, never rewrite inputs."""
import json
import copy
import math
import os
import re
from pathlib import Path

def plain(value):
    if hasattr(value,'tolist'):return value.tolist()
    return value

def native_speed(points,maximum):
    distances=[math.sqrt(sum(float(v)**2 for v in point)) for point in plain(points)]
    differences=[b-a for a,b in zip(distances,distances[1:])][:3]
    return sum(differences)/len(differences)*maximum if differences else None

def install(agent):
    if getattr(agent,'_speed_audit_installed',False):return
    agent._speed_audit_installed=True
    cache={}
    for index,manager in enumerate(agent.infer.trust_risk_decision):
        original=manager.step
        def wrap_decision(original,index):
            def wrapped(*args,**kwargs):
                raw=kwargs.get('raw_waypoints',args[0] if args else None)
                # Snapshot before calling the original in case it mutates its array.
                points=copy.deepcopy(plain(raw))
                result=original(*args,**kwargs)
                cache[index]=dict(step=agent.step,raw_planner_waypoints=points,
                                  level=int(result.level),state=str(result.state),
                                  control_mode=str(result.control_mode),
                                  physical_execution=bool(getattr(result,'physical_execution',False)),
                                  decision_command_speed=float(result.command_speed),planner_dt=float(result.planner_dt))
                if index==0:
                    save_selection(agent,kwargs.get('ego_actor'),result)
                return result
            return wrapped
        manager.step=wrap_decision(original,index)
    for index,controller in enumerate(agent.infer.controller):
        original=controller.run_step
        def wrap_control(original,index,controller):
            def wrapped(route_info):
                decision=cache.get(index)
                if decision and decision['step']!=agent.step:raise RuntimeError('Stale speed-audit decision')
                points=decision['raw_planner_waypoints'] if decision else plain(route_info['waypoints'])
                maximum=float(controller.config['max_speed'])
                raw_speed=native_speed(points,maximum)
                physical=bool(route_info.get('trust_risk_physical_execution',False))
                command=route_info.get('trust_risk_command_speed')
                reconstructed=max(0,min(maximum,float(command))) if physical else native_speed(route_info['waypoints'],maximum)
                output=original(route_info)
                if index==0:
                    save_controller_plan(agent,plain(route_info['waypoints']))
                metadata=str(output[3].get(1,''))
                match=re.search(r'target_speed: ([+-]?[0-9.]+)',metadata)
                record=dict(step=agent.step,ego_index=index,method=os.environ['TRUSTRISK_METHOD_LABEL'],
                            raw_native_target_speed_mps=raw_speed,
                            command_speed_mps=float(command) if command is not None else None,
                            reconstructed_controller_target_mps=reconstructed,
                            controller_reported_target_rounded_mps=float(match.group(1)) if match else None,
                            physical_execution=physical,decision=decision,
                            trust_risk_enabled=bool(route_info.get('trust_risk_enabled',False)),
                            trust_risk_control_mode=str(route_info.get('trust_risk_control_mode','off')),
                            input_target=plain(route_info['target']),input_waypoints=plain(route_info['waypoints']),raw_planner_waypoints=points,
                            ego_speed=plain(route_info['speed']),controller_metadata=metadata,
                            returned_control=dict(steer=float(output[0]),throttle=float(output[1]),brake=float(output[2])),
                            note='Native/reconstructed speeds recomputed in Python float; actual controller target also recorded rounded to 0.01m/s')
                path=Path(os.environ['TRUSTRISK_RSU_TRACE'])
                path=path.with_name(path.stem.replace('_timing','')+'_speed_audit.jsonl')
                with path.open('a',encoding='utf8') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
                return output
            return wrapped
        controller.run_step=wrap_control(original,index,controller)
