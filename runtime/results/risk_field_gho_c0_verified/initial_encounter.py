"""One explicit initial condition, before the first active trial frame."""
import math

def initialize(scene,snapshot):
    spec=scene.case.get('initial_velocity_setup')
    if not spec:return None
    if scene.ticks!=40 or spec.get('apply_after_settling_tick')!=40 or spec.get('version')!='INITIAL_ENCOUNTER_STATE_V1':
        raise ValueError('Initial velocity may only be assigned at the fixed pre-trial boundary')
    if getattr(scene,'_initial_velocity_assigned',False):raise ValueError('Repeated initial velocity assignment')
    import carla
    records=[]
    for role,actor in [('ego',scene.ego),('target',scene.target)]:
        speed=float(spec[role+'_mps'])
        if role=='target' and scene.case.get('target_hold'):speed=0.
        if not 0<=speed<=12. or not actor.type_id.startswith('vehicle.'):raise ValueError('Unsupported initial state')
        yaw=math.radians(scene.case[role+'_path'][0]['yaw'])
        vector=dict(x=speed*math.cos(yaw),y=speed*math.sin(yaw),z=0.)
        actor.set_target_velocity(carla.Vector3D(**vector))
        records.append(dict(role=role,actor_id=actor.id,requested_speed_mps=speed,velocity=vector))
    scene._initial_velocity_assigned=True
    result=dict(version=spec['version'],issued_at_last_settling_frame=snapshot.frame,first_active_frame=snapshot.frame+1,
        records=records,position_resets=0,active_frame_velocity_resets=0,continuous_velocity_override=False,
        scope='Declared moving initial condition at trial boundary; static sensor warmup preceding it is disclosed')
    scene.write('initial_velocity_setup',result)
    return result
