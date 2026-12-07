"""Also offer smooth joins before an upcoming public-route direction change."""
from pathlib import Path


def stage(folder):
    package=Path(folder)/'l2_field'
    path=package/'route_recovery.py';text=path.read_text()
    old='    return lateral>.20 or angle>8.'
    new='''    route=np.asarray(reference,dtype=float)
    steps=np.diff(route,axis=0)
    lengths=np.linalg.norm(steps,axis=1)
    stations=np.r_[0.,np.cumsum(lengths)]
    forward=steps[(stations[:-1]<=8.)&(lengths>1e-8)]
    headings=np.unwrap(np.arctan2(forward[:,0],forward[:,1]))
    bend=float(np.degrees(np.max(np.abs(headings-headings[0])))) if len(headings) else 0.
    return lateral>.20 or angle>8. or bend>8.'''
    if text.count(old)!=1:raise ValueError('Unknown recovery geometry scope')
    text=text.replace(old,new);compile(text,str(path),'exec');path.write_text(text)
    path=package/'lattice.py';text=path.read_text()
    old='speed_cap,(2.,3.,4.)):'
    if text.count(old)!=1:raise ValueError('Unknown short-join scope')
    text=text.replace(old,'speed_cap,(2.,3.,4.,6.,9.,12.)):')
    compile(text,str(path),'exec');path.write_text(text)
