import json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import carla
sys.path.insert(0,'experiments/risk_field_decision')
from bev.risk_layer import RiskLayer
from l2_field.field import OccupancyField
base=Path('results/bev_risk_20261112'); run=base/'RTV_Q08'
def rows(d,pattern):
 return list(map(json.loads,next(d.glob(pattern)).open()))
display=rows(base,'display.jsonl');fields={r['step']:r for r in rows(run,'field_frames.jsonl')}
controls=rows(run,'*applied_control.jsonl');poses={r['context']['step']:r['context'] for r in rows(run,'*perception.jsonl')}
audit=json.loads((run/'field_audit.json').read_text())
assert audit['native_status']=='Completed' and all(audit['checks'].values())
assert [r['frame'] for r in display]==[r['frame'] for r in controls]
mismatch=[];expected=None
for frame,control in zip(display,controls):
 step=control['step']
 if step in fields:
  row=fields[step]
  expected=row if row['field_built'] and row['level']==2 else None
 active=expected is not None
 if (frame['step']!=(expected['step'] if active else None) or
     frame['cached']!=(poses[expected['step']]['frame'] if active else None) or
     frame['heat']!=active):mismatch.append(frame)
assert not mismatch,mismatch[:2]
visible=[r for r in display if r['heat']]
assert visible
saved=json.loads((base/'interaction.json').read_text());packet=saved['packet']
assert packet['tracks']==fields[packet['step']]['tracks']
decision=poses[packet['step']]
pose=decision['ego_pose']
tf=carla.Transform(carla.Location(**{k:pose[k] for k in ('x','y','z')}),carla.Rotation(**{k:pose[k] for k in ('yaw','pitch','roll')}))
raw=np.array(Image.open(base/'interaction_raster.png').convert('RGBA'))
center_checks=[]
for tr in packet['tracks']:
 for right,fwd in tr['xy']:
  w=tf.transform(carla.Location(x=fwd,y=right))
  u,v=np.rint((np.array([w.x,w.y])-saved['map_origin'])*saved['ppm']).astype(int)-[saved['left'],saved['top']]
  if 0<=u<raw.shape[1] and 0<=v<raw.shape[0]:
   center_checks.append(int(raw[v,u,3]))
assert center_checks and min(center_checks)>125,center_checks
old=rows(Path('results/native_bev_20261112/RTV_Q08'),'*perception.jsonl')
xy_error=max(np.hypot(r['context']['ego_pose']['x']-poses[r['context']['step']]['ego_pose']['x'],
                      r['context']['ego_pose']['y']-poses[r['context']['step']]['ego_pose']['y']) for r in old)
from types import SimpleNamespace as NS
origin=saved['map_origin'];scale=saved['ppm']
roads=NS(origin=origin,scale=scale,pixel=lambda x,y:(round((x-origin[0])*scale),round((y-origin[1])*scale)))
times=[]
for step,r in fields.items():
 if not r['field_built']:continue
 # Benchmark the same renderer using the saved number of hypotheses / geometry per decision.
 p=poses[step]['ego_pose'];a=np.deg2rad(p['yaw'])
 data=dict(tracks=r['tracks'],dt=r['dt'],horizon=r['horizon'],origin=(p['x'],p['y']),basis=[[-np.sin(a),np.cos(a)],[np.cos(a),np.sin(a)]])
 t=time.perf_counter();RiskLayer().build(roads,data);times.append(1000*(time.perf_counter()-t))
report=dict(case=audit['case'],condition=audit['condition'],status=audit['native_status'],route_pct=audit['route_pct'],collision=audit['collisions'],
 frames=len(display),heat_frames=len(visible),field_decisions=len({r['step'] for r in visible}),mismatches=len(mismatch),
 saved_frame=saved['frame'],saved_decision=packet['step'],source_pose_yaw=pose['yaw'],independent_projected_center_checks=len(center_checks),
 min_alpha_on_forecast_centers=min(center_checks),max_decision_position_difference_m=xy_error,
 offline_rebuild_ms_p50_p95=np.percentile(times,[50,95]).tolist())
(base/'risk_audit.json').write_text(json.dumps(report,indent=2))
print(report)
