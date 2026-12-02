"""Read-only native LiDAR geometry audit. GT stays in audit files only."""
import json
import numpy as np
from pathlib import Path
SCENE=None
SEEN=set()

def configure(scene):
    global SCENE
    SCENE=scene

def matrix(transform):
    # Basis transform avoids CARLA-version-specific get_matrix availability.
    import carla
    pts=[carla.Location(x=x,y=y,z=z) for x,y,z in [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]]
    transform.transform(pts)
    xyz=np.array([[p.x,p.y,p.z] for p in pts],dtype=float)
    result=np.eye(4);result[:3,3]=xyz[0];result[:3,:3]=(xyz[1:]-xyz[0]).T
    return result

def counts(points,sensor_to_world,box_to_world,extent):
    a=np.asarray(points)
    if a.ndim!=2 or a.shape[1]!=4 or not np.all(np.isfinite(a)):
        raise ValueError('Expected finite native CARLA Nx4 ray-cast LiDAR')
    relative=np.linalg.solve(box_to_world,sensor_to_world)
    local=a[:,:3].dot(relative[:3,:3].T)+relative[:3,3]
    extent=np.asarray(extent,dtype=float)
    tight=np.all(np.abs(local)<=extent,axis=1)
    expanded=np.all(np.abs(local)<=extent+.05,axis=1)
    return int(tight.sum()),int(expanded.sum())

def observe(raw,sensor,source):
    import carla
    scene=SCENE
    if scene is None:raise RuntimeError('Visibility observer not configured')
    frame,points=raw;snap=scene.world.get_snapshot()
    if int(frame)!=snap.frame:raise RuntimeError('Native visibility source/world frame mismatch')
    target=snap.find(scene.target.id)
    if target is None:
        record=dict(frame=int(frame),source=source,status='TARGET_ABSENT',tight_count=None)
    else:
        bb=scene.target.bounding_box
        box=matrix(target.get_transform()).dot(matrix(carla.Transform(bb.location,bb.rotation)))
        sensor_tf=matrix(sensor.get_transform())
        extent=[bb.extent.x,bb.extent.y,bb.extent.z]
        tight,expanded=counts(points,sensor_tf,box,extent)
        elapsed=snap.timestamp.elapsed_seconds-scene.trigger.time if scene.trigger.time is not None else None
        record=dict(frame=int(frame),source=source,status='MEASURED',world_time=snap.timestamp.elapsed_seconds,
                    after_trigger_s=elapsed,sensor_id=sensor.id,sensor_type=sensor.type_id,
                    sensor_attributes=dict(sensor.attributes),sensor_to_world=sensor_tf.tolist(),
                    target_box_to_world=box.tolist(),target_extent=extent,target_id=scene.target.id,
                    total_points=len(points),tight_count=tight,expanded_005m_count=expanded,
                    association='Nonsemantic points inside same-frame GT OBB; possible background/other-object contamination; not target detection',
                    snapshot_path=None)
        if source not in SEEN or (elapsed is not None and 0<=elapsed<=4):
            folder=scene.folder/(scene.prefix+'_native_points');folder.mkdir(exist_ok=True)
            filename=source+'_'+str(frame)+'.npz'
            np.savez_compressed(str(folder/filename),points=np.asarray(points))
            record['snapshot_path']=folder.name+'/'+filename
        SEEN.add(source)
    if scene.world.get_snapshot().frame!=snap.frame:raise RuntimeError('World advanced during visibility observation')
    with (scene.folder/(scene.prefix+'_native_visibility.jsonl')).open('a',encoding='utf8') as stream:
        stream.write(json.dumps(record,allow_nan=False)+'\n')

def ego(agent,input_data):
    scene=SCENE
    sensors=[a for a in scene.world.get_actors().filter('sensor.lidar.ray_cast') if a.parent is not None and a.parent.id==scene.ego.id]
    if len(sensors)!=1:raise RuntimeError('Expected exactly one ego native ray-cast LiDAR')
    observe(input_data['lidar_0'],sensors[0],'ego')

def rsu(unit,raw):
    sensors=[a for a in unit._sensors_list if a.type_id=='sensor.lidar.ray_cast']
    if len(sensors)!=1:raise RuntimeError('Expected exactly one native RSU ray-cast LiDAR')
    observe(raw['rsu_{}_lidar'.format(unit.id)],sensors[0],'rsu')
