"""Continue CUT target station beyond ego endpoint using its measured tail arc.
Only the independent physical reference uses this module. No method changes.
"""
import math


def arc(path):
    result=[0.]
    for a,b in zip(path,path[1:]):result.append(result[-1]+math.hypot(b['x']-a['x'],b['y']-a['y']))
    return result


def tail_anchor(case):
    ep,tp=case['ego_path'],case['target_path'];ea,ta=arc(ep),arc(tp);p=ep[-1];best=None
    for i,(a,b) in enumerate(zip(tp,tp[1:])):
        dx,dy=b['x']-a['x'],b['y']-a['y'];den=dx*dx+dy*dy
        if den<=1e-10:continue
        u=max(0.,min(1.,((p['x']-a['x'])*dx+(p['y']-a['y'])*dy)/den))
        distance=math.hypot(p['x']-a['x']-u*dx,p['y']-a['y']-u*dy)
        item=(distance,ta[i]+u*math.sqrt(den),i)
        if best is None or item<best:best=item
    if best is None or best[0]>.05 or ta[-1]-best[1]<20.:
        raise ValueError('CUT target tail does not provide verified ego-end continuation')
    return dict(revision='CUT_REFERENCE_TAIL_ARC_V1',ego_end_s=ea[-1],target_at_ego_end_s=best[1],
                anchor_error_m=best[0],target_tail_m=ta[-1]-best[1])


def continued_progress(anchor,target_s,clipped_projection):
    if target_s<=anchor['target_at_ego_end_s']:return clipped_projection
    return anchor['ego_end_s']+target_s-anchor['target_at_ego_end_s']
