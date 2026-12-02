"""M1: shared full geometry/keep path, fixed time-to-conflict braking only."""
import json,os,types
from pathlib import Path
import numpy as np
from physical_baseline import BaselineResult,baseline_step

class Result(BaselineResult):
    def to_dict(self):
        d=super().to_dict();d.update(safety_evaluated=True,baseline_ablation=False,
            method='M1',ttc_s=self.ttc,release_hold_s=self.release_hold,
            scope='Development threshold baseline; not safety approval')
        return d
    def overlay_text(self):return self.state+': fixed TTC braking baseline'

def step(self,raw_waypoints,predictions,ego_speed,timestamp=None,ego_actor=None,**kwargs):
    # Retain full step() preprocessing and the same physical keep/cruise path.
    base=baseline_step(self,raw_waypoints,predictions,ego_speed,timestamp=timestamp,
                       ego_actor=ego_actor,**kwargs)
    cfg=self._m1_config;now=float(timestamp)
    earliest=None;critical=None
    for prediction in predictions:
        future=self._prediction_positions(prediction)
        if len(future)<2:raise ValueError('M1 requires at least two future CV samples')
        # First prediction is at dt, not t=0. No target actor lookup or GT access.
        current=future[0]-(future[1]-future[0])
        times,gaps,_,_=self._physical_clearances(base.selected,prediction,current)
        hits=np.flatnonzero(gaps<=cfg['clearance_m'])
        t=float(times[hits[0]]) if len(hits) else None
        if t is not None and (earliest is None or t<earliest):
            earliest=t;critical=int(prediction.track_id)
    hazard=earliest is not None and earliest<=cfg['ttc_s']
    last=getattr(self,'_m1_last_time',None)
    if last is not None and now<last:raise ValueError('M1 clock moved backwards')
    self._m1_last_time=now
    if hazard:self._m1_braking=True;self._m1_clear_since=None
    elif getattr(self,'_m1_braking',False):
        if self._m1_clear_since is None:self._m1_clear_since=now
        if now-self._m1_clear_since+1e-8>=cfg['release_s']:self._m1_braking=False
    braking=getattr(self,'_m1_braking',False)
    result=Result(self,base.selected)
    result.ttc=earliest;result.release_hold=cfg['release_s']
    result.level=3 if braking else 0
    result.state='M1_BRAKE' if braking else 'M1_CRUISE'
    result.reason='fixed_ttc_threshold' if hazard else ('fixed_release_hysteresis' if braking else 'no_threshold_conflict')
    if braking:
        # Same physical emergency trajectory builder, without full risk arbitration.
        import importlib
        module=importlib.import_module(type(self).__module__)
        count=max(2,len(raw_waypoints));distance=max(2.,float(ego_speed)*count*self.planner_dt)
        forward=module.curvature_path(np.linspace(distance/count,distance,count),self._nominal_curvature or 0.)
        path=module.PathCandidate('keep',forward,reason='physical_current_steering_brake')
        profile=module.MotionProfile('emergency_stop','stop',0.,stop_seconds=2.)
        selected=self._combine_path_profile(path,profile)
        result.selected=selected;result.waypoints=self._trustrisk_to_planner(selected.waypoints)
        result.command_speed=0.;result.control_mode='emergency_brake'
    path=os.environ.get('TRUSTRISK_RSU_TRACE')
    if path:
        p=Path(path);p=p.with_name(p.stem.replace('_timing','')+'_m1.jsonl')
        with p.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(timestamp=now,state=result.state,ttc_s=earliest,critical_track=critical,
                hazard=hazard,config=cfg,prediction_count=len(predictions),command_speed=result.command_speed,
                selected_path=result.selected.path.name,selected_profile=result.selected.profile.name),allow_nan=False)+'\n')
    return result

def install(agent):
    if os.environ.get('TRUSTRISK_METHOD_LABEL')!='M1':return
    if getattr(agent,'_m1_installed',False):return
    if not agent.infer.trust_risk_enabled or agent.infer.trust_risk_mode!='perception':
        raise RuntimeError('M1 requires shared perception input')
    cfg=json.loads(Path(__file__).with_name('M1_CONFIG.json').read_text())
    if cfg['ttc_s']<=0 or cfg['clearance_m']<0 or cfg['release_s']<0:raise ValueError('Invalid M1 config')
    for manager in agent.infer.trust_risk_decision:
        manager._m1_config=cfg;manager._m1_braking=False;manager._m1_clear_since=None
        manager._base_step=types.MethodType(step,manager)
    agent._m1_installed=True
    print('[M1] shared_input_fixed_ttc_brake development_config',flush=True)
