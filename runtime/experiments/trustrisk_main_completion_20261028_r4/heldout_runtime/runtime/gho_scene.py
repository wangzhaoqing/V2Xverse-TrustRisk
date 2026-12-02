"""Actors/observation only. Method controls are returned unchanged after staging.
GT in this module controls scenario targets and terminal bookkeeping, not ego risk arbitration.
"""
import hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
import carla
import road_occupancy
import online_contract
from event_protocol import release
from arrival_trigger import update as arrival_update
from motion import Follower,lengths
from scene_core import Trigger,local_xy,corners,path_control,overlap
from scene_geometry import state,trans

class PilotEnd(RuntimeError):pass

class Scene:
    def __init__(self,world,ego):
        self.world=world;self.ego=ego;self.case=json.loads((Path(__file__).parent/'site.json').read_text());self.family=self.case['family']
        self.contract_sha256=online_contract.validate(self.case) if self.case.get('online_contract') else None
        trace=Path(os.environ['TRUSTRISK_RSU_TRACE']);self.folder=trace.parent;self.prefix=trace.stem.replace('_timing','')
        self.owned=[];self.sensors=[];self.events=[];self.lights=[];self.target=None;self.occluder=None;self.destroyed=False;self.terminal=None
        self.last_frame=None;self.last_row=None;self.ticks=0;self.begin=None;self.still_since=None;self.index=1;self.merge_time=None
        self.trigger=Trigger(self.case['trigger_distance_m'],self.case['start_delay_s']) if self.family=='GHO' else SimpleNamespace(time=None)
        self.ef=Follower(self.case['ego_path']);self.tf=Follower(self.case['target_path']);self.weather=world.get_weather()
        if hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()!=self.case['opendrive_sha256']:raise RuntimeError('Map hash mismatch')
        if ego.type_id!=self.case['ego_blueprint']:raise RuntimeError('Ego blueprint mismatch')
        try:
            world.set_weather(carla.WeatherParameters.ClearNoon)
            # One setup placement before settling; never reposition ego in motion.
            ego.set_transform(trans(carla,self.case['ego_path'][0],.35))
            if self.family in ('ULT','IVI','RTV'):
                for light in world.get_actors().filter('traffic.traffic_light*'):
                    self.lights.append((light,light.get_state(),light.is_frozen()));light.set_state(carla.TrafficLightState.Green);light.freeze(True)
            self.target=self.spawn(self.case['target_blueprint'],self.case['target_path'][0],self.case.get('walker_spawn_lift_m',.5) if self.family=='GHO' else .35)
            self.target.apply_control(carla.WalkerControl(speed=0.) if self.family=='GHO' else carla.VehicleControl(brake=1.))
            if self.family=='GHO':
                self.occluder=self.spawn(self.case['occluder_blueprint'],self.case['occluder'],0.)
                self.occluder.apply_control(carla.VehicleControl(brake=1.,hand_brake=True))
            for role,actor in [('ego',ego),('target',self.target)]:
                sensor=world.spawn_actor(world.get_blueprint_library().find('sensor.other.collision'),carla.Transform(),attach_to=actor);self.sensors.append(sensor)
                sensor.listen(lambda event,r=role:self.events.append(dict(role=r,frame=event.frame,t=event.timestamp,other_id=event.other_actor.id,other_type=event.other_actor.type_id)))
            self.write('setup',dict(family=self.family,ego_id=ego.id,target_id=self.target.id,method=os.environ['TRUSTRISK_METHOD_LABEL'],ego_control='METHOD_AFTER_FIXED_STAGING',signal_policy='ALL_GREEN_ISOLATED' if self.lights else 'UNCHANGED',legal_approval=False,lights=[dict(id=x.id,original_state=str(s),original_frozen=f) for x,s,f in self.lights],calibration_speed_mps=self.case['ego_speed_mps'],actual_speed_policy='native method output; no forced speed'))
        except Exception:self.close();raise
    def write(self,suffix,data):
        (self.folder/(self.prefix+'_'+suffix+'.json')).write_text(json.dumps(data,indent=2))
    def spawn(self,name,pose,lift):
        bp=self.world.get_blueprint_library().find(name)
        if bp.has_attribute('is_invincible'):bp.set_attribute('is_invincible','false')
        if bp.has_attribute('role_name'):bp.set_attribute('role_name','trustrisk_method_target')
        attempted=trans(carla,pose,lift)
        wp=self.world.get_map().get_waypoint(attempted.location,project_to_road=False,lane_type=carla.LaneType.Any)
        record=dict(blueprint=name,pose=pose,spawn_lift_m=lift,attempted_transform=str(attempted),
                    map_lane=None if wp is None else dict(road_id=wp.road_id,lane_id=wp.lane_id,lane_type=str(wp.lane_type),z=wp.transform.location.z),
                    automatic_retry=False)
        actor=self.world.try_spawn_actor(bp,attempted)
        record.update(spawned=actor is not None,actor_id=actor.id if actor is not None else None)
        with (self.folder/'spawn_attempts.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        if actor is None:raise RuntimeError('Scenario actor spawn failed: '+name)
        self.owned.append(actor);return actor
    def finish(self,reason,snap):
        self.terminal=dict(reason=reason,frame=snap.frame,time=snap.timestamp.elapsed_seconds,events=list(self.events),target_path_completed=bool(self.last_row and self.last_row['target_path_completed']),event_triggered=self.trigger.time is not None,scope='Diagnostic controlled terminal; evaluator may mark AgentError; not official score')
        self.terminal['snapshot']={}
        for role,actor in [('ego',self.ego),('target',self.target)]:
            if actor is not None and snap.find(actor.id) is not None:
                try:self.terminal['snapshot'][role]=state(actor,snap)
                except Exception as exc:self.terminal['snapshot'][role]=dict(read_error=repr(exc))
        self.write('terminal',self.terminal)
        raise PilotEnd('TRUSTRISK_PILOT_TERMINAL:'+reason)
    def tick(self):
        snap=self.world.get_snapshot();self.ticks+=1
        if self.last_frame is not None and snap.frame!=self.last_frame+1:raise RuntimeError('World frame gap / multiple tick owners')
        self.last_frame=snap.frame;settling=self.ticks<=40
        if self.events:
            if settling:self.finish('INVALID_SETTLING_COLLISION',snap)
            # Primary observed accident wins over later disappearance/rollover.
            ego_involved=any(e['role']=='ego' or e['other_id']==self.ego.id for e in self.events)
            self.finish('COLLISION' if ego_involved else 'INVALID_TARGET_COLLISION',snap)
        if snap.find(self.target.id) is None:self.finish('INVALID_TARGET_MISSING_WITHOUT_COLLISION',snap)
        e=state(self.ego,snap);t=state(self.target,snap);es,ee=self.ef.locate(e);ts,te=self.tf.locate(t)
        if self.ticks==40:
            if self.family=='RTV' and abs(t['ey']-.18625812232494354)>.0001:self.finish('INVALID_BICYCLE_WIDTH_ASSUMPTION',snap)
            if overlap(e,t) or es>2 or ts>2 or ee>1 or te>1 or e['speed']>.15 or t['speed']>.15:self.finish('INVALID_INITIAL_STATE',snap)
            if self.occluder is not None:
                import placement_guard
                oc=state(self.occluder,snap);screen=placement_guard.check(oc,t,self.case['origin']);self.write('placement',screen)
                if not screen['placement_screen'] or overlap(e,oc) or overlap(t,oc):self.finish('INVALID_OCCLUDER',snap)
        if not settling and self.begin is None:self.begin=snap.timestamp.elapsed_seconds
        elapsed=0. if self.begin is None else snap.timestamp.elapsed_seconds-self.begin
        active=False;arrival_eta=None;arrival_reason=None
        if not settling:
            if self.family=='GHO':
                front=max(local_xy(dict(x=x,y=y),self.case['origin'])[0] for x,y in corners(e));active=release(self.trigger,front,snap.timestamp.elapsed_seconds,elapsed,self.case.get('release_deadline_s'))
            elif self.case.get('online_contract'):
                self.trigger.time,arrival_reason,arrival_eta=online_contract.release_step(self.case,self.trigger.time,es,e['speed'],snap.timestamp.elapsed_seconds)
                self.trigger.reason=arrival_reason;active=self.trigger.time is not None
            elif self.family=='ULT' and self.case.get('alignment_revision')=='ULT_ARRIVAL_WINDOW_DEV1':
                self.trigger.time,arrival_reason,arrival_eta=arrival_update(self.trigger.time,es,e['speed'],snap.timestamp.elapsed_seconds,self.case['conflict_ego_s'],self.case['measured_target_arrival_s'],tuple(self.case['release_window_s']),self.case['minimum_trigger_speed_mps'])
                if arrival_reason=='CURRENT_SPEED_ETA':self.trigger.reason=arrival_reason
                active=self.trigger.time is not None
            else:
                if self.trigger.time is None and es>=self.case.get('target_release_ego_s',0.):self.trigger.time=snap.timestamp.elapsed_seconds
                active=self.trigger.time is not None
        if self.family=='GHO':
            dx=dy=v=0.
            if active and not self.case.get('target_hold'):self.index,dx,dy,v=path_control(t['transform'],self.case['target_path'],self.index,self.case['target_speed_mps'])
            command=dict(direction=[dx,dy],speed=v);done=self.case.get('target_hold',False) or self.index>=len(self.case['target_path'])
            self.target.apply_control(carla.WalkerControl(direction=carla.Vector3D(dx,dy,0),speed=v))
        else:
            target_speed=self.case['target_speed_mps']
            if self.family=='CUT' and not self.case.get('negative_control') and ts>=self.case['conflict_target_s'] and self.merge_time is None:self.merge_time=snap.timestamp.elapsed_seconds
            decel=self.case.get('post_merge_deceleration')
            if decel and self.merge_time is not None and snap.timestamp.elapsed_seconds-self.merge_time>=decel['delay_s']:target_speed=decel['speed_mps']
            command,_,_,done=self.tf.command(t,target_speed,settling or not active or elapsed<self.case['target_start_delay_s'] or self.case.get('target_hold',False));self.target.apply_control(carla.VehicleControl(**command))
            done=done or self.case.get('target_hold',False)
        staging=settling or elapsed<self.case['ego_start_delay_s']
        row=dict(online_contract_sha256=self.contract_sha256,arrival_gate_reason=arrival_reason,estimated_ego_arrival_s=arrival_eta,frame=snap.frame,t=snap.timestamp.elapsed_seconds,elapsed=elapsed,staging=staging,active=active,target_motion_commanded=active and not self.case.get('target_hold',False) and elapsed>=self.case.get('target_start_delay_s',0.),trigger_time=self.trigger.time,trigger_reason=getattr(self.trigger,'reason',None),ego=e,target=t,ego_s=es,target_s=ts,ego_error_m=ee,target_error_m=te,target_path_completed=done,target_control=command,sampled_obb_overlap=overlap(e,t),control_authority='STAGING' if staging else 'METHOD')
        if not staging:road_occupancy.record(self,e,snap.frame,es,ee)
        self.last_row=row
        with (self.folder/(self.prefix+'_scene.jsonl')).open('a') as f:f.write(json.dumps(row)+'\n')
        if te>3.5:self.finish('INVALID_TARGET_TRACKING',snap)
        if abs(t['roll'])>45:self.finish('INVALID_TARGET_ROLLOVER_WITHOUT_CALLBACK',snap)
        if abs(e['roll'])>45:self.finish('EGO_ROLLOVER',snap)
        if not staging:
            if e['speed']<.1:
                if self.still_since is None:self.still_since=snap.timestamp.elapsed_seconds
                if snap.timestamp.elapsed_seconds-self.still_since>=30:self.finish('BLOCKED_30S',snap)
            else:self.still_since=None
            if elapsed>=120:self.finish('TIME_BUDGET_120S',snap)
        return staging
    def observe_controls(self,agent,controls,provider):
        # No replacement, clipping, emergency arbitration or ego.apply_control.
        def pack(c):return None if c is None else dict(throttle=float(c.throttle),brake=float(c.brake),steer=float(c.steer),reverse=bool(c.reverse))
        if len(controls)!=1 or controls[0] is None:raise RuntimeError('Expected one real ego control')
        snap=self.world.get_snapshot()
        with (self.folder/(self.prefix+'_applied_control.jsonl')).open('a') as f:f.write(json.dumps(dict(frame=snap.frame,step=agent.step,provider=provider,method=os.environ['TRUSTRISK_METHOD_LABEL'],returned_controls=[pack(c) for c in controls],unchanged_method_object=provider!='STAGING',scenario_risk_override=False))+'\n')
        return controls
    def close(self):
        if self.destroyed:return
        self.destroyed=True;errors=list(getattr(self,'external_cleanup_errors',[]));ids=[a.id for a in self.sensors+self.owned]
        for sensor in self.sensors:
            try:sensor.stop()
            except Exception as exc:errors.append(repr(exc))
        for actor in list(reversed(self.sensors))+list(reversed(self.owned)):
            try:actor.destroy()
            except Exception as exc:errors.append(repr(exc))
        for light,s,frozen in self.lights:
            try:light.set_state(s);light.freeze(frozen)
            except Exception as exc:errors.append(repr(exc))
        try:self.world.set_weather(self.weather)
        except Exception as exc:errors.append(repr(exc))
        # The evaluator owns ticks. Parent runner verifies removal after it exits.
        self.write('scene_end',dict(owned_ids=ids,ego_id=self.ego.id,cleanup_errors=errors,removal_verification='DEFERRED_TO_RUNNER_AFTER_EVALUATOR',collision_events=self.events,terminal=self.terminal,final_scene=self.last_row,G0_G1='NOT_APPROVED'))


HighRiskScene=Scene
def Scene(world,ego):
    case=json.loads((Path(__file__).parent/"site.json").read_text())
    if "recovery_schedule" in case:
        from recovery_scene import Scene as RecoveryScene
        return RecoveryScene(world,ego)
    if case.get("online_contract"):online_contract.validate(case)
    return HighRiskScene(world,ego)
