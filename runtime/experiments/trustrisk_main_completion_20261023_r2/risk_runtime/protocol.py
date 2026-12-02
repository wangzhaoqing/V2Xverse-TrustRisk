"""Response clock and pre-action source-equivalence evidence."""
import math

def phase(staging,elapsed,intervention,delay):
    if staging or elapsed<intervention-1e-6:return 'RECORDED_PREFIX'
    return 'GT_REFERENCE' if elapsed>=intervention+delay-1e-6 else 'COAST_DELAY'

def compare(row,source):
    delta=max(math.hypot(row[role]['x']-source[role]['x'],row[role]['y']-source[role]['y']) for role in ['ego','target'])
    dv=max(abs(row[role]['speed']-source[role]['speed']) for role in ['ego','target'])
    dt=abs(row['elapsed']-source['elapsed'])
    return dict(position_delta_m=delta,speed_delta_mps=dv,time_delta_s=dt,verified=delta<=.25 and dv<=.2 and dt<=.001)
