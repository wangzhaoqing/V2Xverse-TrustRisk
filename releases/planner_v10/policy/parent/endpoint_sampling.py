"""Uniformly divide the B-spline tail without a tiny terminal chord.

This changes the sampling of the same analytic curve, not its endpoints,
boundary derivatives, vehicle steering limit, or any safety certificate.
"""
import math
from pathlib import Path
import shutil
import numpy as np


def stations(length,spacing=.2):
    if not math.isfinite(length+spacing) or length<=spacing or spacing<=.02:
        raise ValueError('Spline support must exceed the positive sampling interval')
    count=int(math.ceil((length-spacing)/spacing))
    return np.unique(np.r_[0.,.01,.02,np.linspace(spacing,length,count+1)])


def stage(folder):
    package=Path(folder)/'l2_field';path=package/'curve_fallback.py';text=path.read_text()
    original='    stations=np.unique(np.r_[0.,.01,.02,np.arange(.2,arc[-1],.2),arc[-1]])'
    if text.count(original)!=1:raise ValueError('Unsupported spline sampling implementation')
    text=text.replace(original,'    from .endpoint_sampling import stations as sampling_stations\n    stations=sampling_stations(float(arc[-1]))')
    compile(text,str(path),'exec');path.write_text(text)
    shutil.copyfile(str(Path(__file__)),str(package/'endpoint_sampling.py'))
