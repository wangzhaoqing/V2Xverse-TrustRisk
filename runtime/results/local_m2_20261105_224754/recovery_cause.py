"""Read-only diagnostic snapshots; never choose an action or change a result."""
import math
from collections import Counter

def clean(v):
    if hasattr(v,'tolist'):v=v.tolist()
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v):return 'NONFINITE:'+str(v)
    return v

def snapshot(result):
    value=result.to_dict()
    return clean(value)

def summarize(rows):
    selected=[r for r in rows if r.get('physical_execution')]
    counts=Counter();last=[]
    complete=bool(selected)
    for r in selected:
        d=r.get('decision') or {};full=d.get('recovery_cause')
        if not isinstance(full,dict):complete=False;continue
        state=d.get('state');speed=r.get('command_speed_mps');brake=(r.get('returned_control') or {}).get('brake',0)
        label='OTHER'
        if state in ('NORMAL','M1_CRUISE') and speed is not None and speed<r.get('brake_speed_threshold',.1) and brake:
            label='LOW_NOMINAL_COMMAND_BRAKED'
        elif state=='TAKEOVER':
            label='TAKEOVER_ZERO_SAFE_MOVING' if full.get('safe_moving_count')==0 else 'TAKEOVER_REVIEW_RELEASE_AND_CURRENT_RISK'
        counts[label]+=1
        last.append(dict(step=r['step'],state=state,classification=label,command_speed=speed,reason=full.get('reason'),safe_moving_count=full.get('safe_moving_count'),release_safe_frames=full.get('release_safe_frames'),release_required_frames=full.get('release_required_frames')))
    return dict(records_complete=complete,records=len(selected),classifications=dict(counts),last_records=last[-10:],scope='Read-only mechanism evidence; classifications are not proof of root cause, clearance or safe recovery',automatic_safety_pass=False)
