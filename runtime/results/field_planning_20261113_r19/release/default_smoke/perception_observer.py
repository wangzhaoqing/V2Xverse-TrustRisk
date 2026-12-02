"""Record existing detector/tracker interfaces; never query scenario target GT."""
import json,math,os
from pathlib import Path

def plain(value,nonfinite,path='root'):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    if hasattr(value,'tolist'):value=value.tolist()
    if isinstance(value,dict):return {str(k):plain(v,nonfinite,path+'.'+str(k)) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v,nonfinite,path+'['+str(i)+']') for i,v in enumerate(value)]
    if isinstance(value,float) and not math.isfinite(value):nonfinite.append(path);return None
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if hasattr(value,'__dict__'):return plain(vars(value),nonfinite,path)
    raise TypeError('Unsupported observer value at '+path+': '+type(value).__name__)

def wrap(original,emit,context,tracks):
    def observed(ego_actor,timestamp,boxes=(),scores=(),labels=()):
        nonfinite=[]
        inputs=plain(dict(boxes=boxes,scores=scores,labels=labels),nonfinite,'inputs')
        before=context(ego_actor)
        result=original(ego_actor=ego_actor,timestamp=timestamp,boxes=boxes,scores=scores,labels=labels)
        outputs=plain(result,nonfinite,'predictions')
        track_state=plain(tracks(),nonfinite,'tracker_state')
        after=context(ego_actor)
        if before['frame']!=after['frame']:raise RuntimeError('World advanced during perception observation')
        emit(dict(timestamp=float(timestamp),context=before,inputs=inputs,predictions=outputs,
                  tracker_state=track_state,nonfinite_paths=nonfinite,
                  scope='Existing fused detector output to tracker and CV predictions; no GT target association online'))
        return result
    return observed

def install(agent):
    if getattr(agent,'_perception_observer_installed',False):return
    if agent.infer.trust_risk_mode!='perception':raise RuntimeError('Perception observer requires perception mode')
    for index,runtime in enumerate(agent.infer.trust_risk_runtime):
        def make(runtime,index):
            def context(ego):
                snap=ego.get_world().get_snapshot();tf=snap.find(ego.id).get_transform()
                return dict(frame=snap.frame,world_time=snap.timestamp.elapsed_seconds,step=agent.step,ego_index=index,
                            ego_pose=dict(x=tf.location.x,y=tf.location.y,z=tf.location.z,yaw=tf.rotation.yaw,pitch=tf.rotation.pitch,roll=tf.rotation.roll),
                            future_dt=runtime.future_dt,horizon_steps=runtime.horizon_steps)
            def emit(record):
                path=Path(os.environ['TRUSTRISK_RSU_TRACE']);path=path.with_name(path.stem.replace('_timing','')+'_perception.jsonl')
                with path.open('a',encoding='utf8') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
            return wrap(runtime.get_predictions,emit,context,lambda:runtime.tracker._tracks)
        runtime.get_predictions=make(runtime,index)
    agent._perception_observer_installed=True
