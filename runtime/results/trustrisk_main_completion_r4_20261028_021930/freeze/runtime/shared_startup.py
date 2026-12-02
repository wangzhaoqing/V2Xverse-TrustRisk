"""Common fixed staging only. No target state or risk arbitration enters here."""
import json,os
VERSION='SHARED_SENSOR_BOOTSTRAP8_SETTLE40_V1'

def choose(nominal,staging,brake_factory):
 if len(nominal)!=1 or nominal[0] is None:raise RuntimeError('Expected one real ego control')
 return [brake_factory()] if staging else nominal

def return_controls(agent,nominal,provider):
 import carla
 scene=agent._gho_scene;row=scene.last_row;snap=scene.world.get_snapshot()
 if row is not None and row['frame']!=snap.frame:raise RuntimeError('Stale scene at shared staging return')
 staging=row is None or row['staging']
 controls=choose(nominal,staging,lambda:carla.VehicleControl(brake=1.))
 def pack(c):return dict(throttle=float(c.throttle),brake=float(c.brake),steer=float(c.steer),reverse=bool(c.reverse))
 actual_provider='STAGING' if staging else provider
 record=dict(frame=snap.frame,step=agent.step,provider=actual_provider,computed_provider=provider,
  method=os.environ['TRUSTRISK_METHOD_LABEL'],returned_controls=[pack(c) for c in controls],
  computed_but_unapplied_controls=[pack(c) for c in nominal] if staging else [],
  unchanged_method_object=not staging,fixed_staging_brake=staging,scenario_risk_override=False,
  startup_revision=VERSION,settling_tick=scene.ticks,startup_target_input_used=False,
  staging_scope='Fixed settling or predeclared scene ego-start delay; target geometry is never read by this adapter')
 with (scene.folder/(scene.prefix+'_applied_control.jsonl')).open('a') as f:f.write(json.dumps(record)+'\n')
 agent.infer.prev_control=controls
 return controls
