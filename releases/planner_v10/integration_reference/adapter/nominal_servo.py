"""Opt-in smooth L0 speed tracking; hazards retain original commands exactly."""
import json
import os
from pathlib import Path

VERSION='L0_SPEED_TRACKING_CANDIDATE_V1'


def command(level,safe,speed,target,curvature,control):
    steer,throttle,brake,meta=control
    error=float(target)-float(speed)
    allowed=(level==0 and safe and speed>=1. and target>=1. and abs(error)<=1.2
             and abs(curvature)<=.05)
    if not allowed:return control,False
    if brake>.05 and error<0.:
        # Keep the target speed. Replace a binary full-brake pulse with a
        # measured-error correction, above the outer .05 brake deadband.
        return (steer,0.,min(float(brake),max(.06,min(.16,-error*.14))),meta),True
    if throttle>0. and error>0.:
        return (steer,min(float(throttle),.12+.22*error),0.,meta),True
    return control,False


def install(agent):
    if os.environ.get('DIVERSITY_SMOOTH_L0')!='1' or getattr(agent,'_smooth_nominal_installed',False):return
    original=agent.infer.controller[0].run_step
    def wrapped(route_info):
        control=original(route_info)
        manager=agent.infer.trust_risk_decision[0]
        result=getattr(manager,'_last_result',None)
        if result is None:return control
        safe=bool(result.selected.metrics.preferred_safe)
        import numpy as np
        speed=float(np.asarray(route_info['speed']).reshape(-1)[0])
        target=float(route_info.get('trust_risk_command_speed',0.))
        level=int(result.level)
        temporal=getattr(result,'temporal_state',{})
        if (int(temporal.get('classified_level', temporal.get('raw_level', -1))) == 0 and result.selected.path.name == 'keep'):
            level=0  # Same certified nominal motion during the L2 exit observation.
        output,changed=command(level,safe,speed,target,
            float(manager._nominal_curvature or 0.),control)
        trace=Path(os.environ['DIVERSITY_TRIAL'])/'nominal_servo.jsonl'
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(step=agent.step,level=result.level,speed=speed,target=target,
                changed=changed,before=list(control[:3]),after=list(output[:3]),version=VERSION))+'\n')
        return output
    agent.infer.controller[0].run_step=wrapped
    agent._smooth_nominal_installed=True
