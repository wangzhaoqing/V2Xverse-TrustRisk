from scene_core import path_control
def target_motion(position,case,index,elapsed):
    event=case.get('development_event',dict(id='GHO_ORIGINAL'));path=case['target_path']
    if event['id'] in ('REC_A1','REC_A2'):
        hold=event['id']=='REC_A2' or elapsed<event['release_at_s']
        if hold:path=path[:2]
    return path_control(position,path,index,case['target_speed'])

def dropout_active(event,elapsed):
    window=event.get('drop_window_s')
    return window is not None and elapsed is not None and window[0]<=elapsed<window[1]
