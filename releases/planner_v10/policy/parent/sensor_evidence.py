"""Passive native sensor evidence, installed only in a separate diagnostic run."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def serial(value):
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    return value


def capture(agent, ego_data, rsu_data, now, quality, world_frame):
    """Called before the original source update. Does not return policy inputs."""
    folder=Path(__file__).resolve().parent.parent/'native_sensor_evidence'
    folder.mkdir(exist_ok=True)
    dataset=agent.infer.perception_dataloader
    rows=[]
    ages=quality.get('aoi_s',[])
    for source,packet,stamp in [('ego',ego_data[0],now),
        ('rsu',rsu_data[0] if rsu_data else None,now-ages[0] if ages and ages[0] is not None else None)]:
        if packet is None or stamp is None:continue
        # Only actual sensor calibration/own-state metadata. No actor lists,
        # labels from the scenario, ground truth, or success flags.
        keep={'x','y','theta','speed','lidar_pose_x','lidar_pose_y','lidar_pose_z'}
        keep.update('camera_'+c+'_'+k for c in ('front','left','right','rear') for k in ('intrinsics','extrinsics'))
        measurements={k:serial(v) for k,v in packet['measurements'].items() if k in keep}
        points=np.asarray(packet['lidar']).copy()
        if points.ndim!=2 or points.shape[1]<3:raise ValueError('Malformed native sensor evidence')
        path=folder/('step{:06d}_{}.npz'.format(agent.step,source))
        if path.exists():raise RuntimeError('Duplicate native sensor capture')
        np.savez_compressed(str(path),lidar=points,measurements=json.dumps(measurements,allow_nan=False))
        rows.append(dict(step=int(agent.step),source=source,capture_time=float(stamp),consumer_time=float(now),
            world_frame=int(world_frame),file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            returns=len(points),model_type=type(agent.infer.perception_model).__name__,
            lidar_only=bool(dataset.load_lidar_file and not dataset.load_camera_file),
            preprocess_range=serial(dataset.pre_processor.params['cav_lidar_range']),
            postprocess_range=serial(dataset.post_processor.params['gt_range']),
            thresholds=serial(dataset.post_processor.params['target_args']),
            role='PASSIVE_REAL_NATIVE_SENSOR_CAPTURE_NO_POLICY_OUTPUT'))
    with (folder/'index.jsonl').open('a') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')


def stage(folder):
    package=Path(folder)/'l2_field'
    shutil.copyfile(str(Path(__file__)),str(package/'sensor_evidence.py'))
    path=package/'online.py';text=path.read_text()
    anchor='    agent._l2_field_session.streams.update(agent.infer, ego_data[0],'
    if text.count(anchor)!=1:raise ValueError('Native capture hook mismatch')
    insert='    from .sensor_evidence import capture as capture_native_sensor_evidence\n    capture_native_sensor_evidence(agent, ego_data, rsu_data, now, quality, world_frame)\n'
    path.write_text(text.replace(anchor,insert+anchor))
