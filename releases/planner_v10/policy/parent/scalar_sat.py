"""Binary64 scalar specialization of the existing four-axis SAT calculation.

Same trigonometric ufuncs, products, pairwise sums, axes and subtraction order.
Array/low-precision/nonfinite inputs retain the original broadcasting path.
This is not an approximate geometry test or a different safety margin.
"""
from functools import lru_cache
from pathlib import Path
import shutil
import numpy as np
from team_code.trustrisk.physical_geometry import box_gap as original


@lru_cache(maxsize=4096)
def axes(hex_yaw):
    yaw=np.asarray(float.fromhex(hex_yaw))
    sine,cosine=float(np.sin(yaw)),float(np.cos(yaw))
    return (sine,cosine),(cosine,-sine)


def box_gap(delta,ego_yaw,other_yaw,ego_extent,other_extent):
    d=np.asarray(delta,dtype=float)
    ey,oy=np.asarray(ego_yaw),np.asarray(other_yaw)
    if (d.shape!=(2,) or ey.shape!=() or oy.shape!=() or
            ey.dtype!=np.float64 or oy.dtype!=np.float64 or
            not np.isfinite(d).all() or not np.isfinite(ey) or not np.isfinite(oy)):
        return original(delta,ego_yaw,other_yaw,ego_extent,other_extent)
    ef,er=axes(float(ey).hex());af,ar=axes(float(oy).hex())
    dx,dy=float(d[0]),float(d[1])
    el,ew=float(ego_extent[0]),float(ego_extent[1])
    al,aw=float(other_extent[0]),float(other_extent[1])
    if not all(np.isfinite(v) for v in (el,ew,al,aw)):
        return original(delta,ego_yaw,other_yaw,ego_extent,other_extent)
    gaps=[]
    for x,y in (ef,er,af,ar):
        e=el*abs(ef[0]*x+ef[1]*y)+ew*abs(er[0]*x+er[1]*y)
        a=al*abs(af[0]*x+af[1]*y)+aw*abs(ar[0]*x+ar[1]*y)
        gaps.append(abs(dx*x+dy*y)-e-a)
    return np.float64(max(gaps))


def stage(folder):
    package=Path(folder)/'l2_field';target=package/'contact.py'
    source=target.read_text()
    anchor='from team_code.trustrisk.physical_geometry import box_gap, path_yaws'
    if source.count(anchor)!=1:raise ValueError('Unknown SAT import')
    source=source.replace(anchor,'from team_code.trustrisk.physical_geometry import path_yaws\nfrom .scalar_sat import box_gap')
    compile(source,str(target),'exec')
    shutil.copyfile(str(Path(__file__)),str(package/'scalar_sat.py'))
    target.write_text(source)
