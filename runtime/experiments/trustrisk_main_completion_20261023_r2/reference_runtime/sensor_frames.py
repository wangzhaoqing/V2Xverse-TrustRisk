"""Read one coherent current frame, discard queued older sensor samples."""
import time
import queue

def current_frame(interface, frame, timeout=5.0):
    wanted=set(interface._sensors_objects)
    wanted.discard(getattr(interface,'_opendrive_tag',None))
    result={};discarded=0;deadline=time.monotonic()+timeout
    while set(result)!=wanted:
        remaining=deadline-time.monotonic()
        if remaining<=0:raise RuntimeError('RSU current-frame timeout; missing '+str(sorted(wanted-set(result))))
        try:tag,source_frame,payload=interface._new_data_buffers.get(timeout=remaining)
        except queue.Empty:raise RuntimeError('RSU current-frame timeout; missing '+str(sorted(wanted-set(result))))
        if tag not in wanted:continue
        if source_frame<frame:
            discarded+=1;continue
        if source_frame>frame:raise RuntimeError('Future RSU frame; possible multiple tick owners')
        result[tag]=(source_frame,payload)
    return result,discarded
