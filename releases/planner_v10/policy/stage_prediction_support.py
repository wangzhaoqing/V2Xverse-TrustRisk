"""Add common prediction support to the existing field/contact computation."""
from pathlib import Path
import shutil


def stage(folder):
    folder = Path(folder)
    package = folder/'l2_field'
    shutil.copyfile(str(Path(__file__).with_name('prediction_support.py')),str(package/'prediction_support.py'))
    shutil.copyfile(str(Path(__file__).with_name('acceleration_trend.py')),str(package/'acceleration_trend.py'))
    shutil.copyfile(str(Path(__file__).with_name('forecast_layers.py')),str(package/'forecast_layers.py'))
    def patch(path,before,after):
        source = path.read_text()
        if source.count(before) != 1:
            raise ValueError('Prediction support staging: '+str(path)+' '+before[:65])
        source = source.replace(before,after)
        compile(source,str(path),'exec')
        path.write_text(source)
    patch(package/'contact.py','from .scalar_sat import box_gap',
        'from .scalar_sat import box_gap\nfrom .prediction_support import size_knots, size_at, size_bound')
    patch(package/'contact.py','return dict(xy=xy, knots=np.arange(len(xy))*field_dt, size=size,',
        'return dict(xy=xy, knots=np.arange(len(xy))*field_dt, size=size, sizes=size_knots(track),')
    patch(package/'contact.py',"enclosing,target['size']))","enclosing,size_bound(target,start,end)))")
    patch(package/'contact.py',"model['extent'],target['size']))","model['extent'],size_at(target,t)))")
    patch(package/'projection_contact.py','import numpy as np',
        'import numpy as np\nfrom .prediction_support import size_bound')
    patch(package/'projection_contact.py',"length, width = target['size']",'length, width = size_bound(target,start,end)')
    patch(package/'field.py','import numpy as np',
        'import numpy as np\nfrom .prediction_support import prepare_tracks, size_knots')
    patch(package/'field.py',"            sizes = track['extent']","            sizes = track['extent']\n            size_knots(track)")
    patch(package/'field.py',"            l_obj, w_obj = tr['extent']","""            l_obj, w_obj = tr['extent']
            if tr.get('extent_knots') is not None:
                sizes = size_knots(tr)
                l_obj, w_obj = [np.interp(t,knots,sizes[:,i]) for i in range(2)]""")
    patch(package/'field.py',"extent=list(extent), geometry=geometry, age=float(pred.age))", """extent=list(extent), geometry=geometry, age=float(pred.age),
                           hits=int(tracked.hits) if tracked is not None else 0,
                           velocity_momentum=float(tracker.velocity_momentum))""")
    patch(package/'field.py',"hits=int(m.get('hits',0))))", "hits=int(m.get('hits',0)), velocity_momentum=float(m['velocity_momentum'])))")
    patch(package/'field.py','return OccupancyField(tracks, dt)','return OccupancyField(prepare_tracks(tracks,dt,manager), dt)')
    # Keep the ranking pass vectorized even for a time-varying occupied body.
    patch(package/'ranking_field_batch.py',"            half_length.append(track['extent'][0])\n            half_width.append(track['extent'][1])", """            sizes = track.get('extent_knots')
            if sizes is None:
                half_length.append(np.full(times.shape,track['extent'][0]))
                half_width.append(np.full(times.shape,track['extent'][1]))
            else:
                sizes = np.asarray(sizes)
                half_length.append(np.interp(times,knots,sizes[:,0]))
                half_width.append(np.interp(times,knots,sizes[:,1]))""")
    patch(package/'ranking_field_batch.py',"        self.yaw, self.sy, self.cy, self.length, self.width, self.weight = (\n            np.asarray(values)[:,None] for values in (yaw,sy,cy,half_length,half_width,confidence))", """        self.yaw, self.sy, self.cy, self.weight = (
            np.asarray(values)[:,None] for values in (yaw,sy,cy,confidence))
        self.length, self.width = np.asarray(half_length), np.asarray(half_width)""")
    patch(folder/'risk_field.py','    hits: int = 1','    hits: int = 1\n    velocity_momentum: float = .65')
    patch(folder/'live_policy.py',"self.boxes[source][r['track_id']], r['hits']))",
        "self.boxes[source][r['track_id']], r['hits'], self.trackers[source].velocity_momentum))")
    patch(folder/'risk_field.py','            if segment_hits(pos, pos + velocity * horizon, lower - pad, upper + pad):', """            from l2_field.prediction_support import roi_motion
            support_start,support_end,support_pad = roi_motion(pos,velocity,pad,
                u.box[2]-yaw if u.box else 0.,u.label,u.hits,u.velocity_momentum,age,horizon)
            if segment_hits(support_start,support_end,lower-support_pad,upper+support_pad):""")
    patch(folder/'risk_field.py','confidence=u.confidence, age=age, sigma=sigma, hits=u.hits,',
        'confidence=u.confidence, age=age, sigma=sigma, hits=u.hits, velocity_momentum=u.velocity_momentum,')
    stage_layers(folder)


def stage_layers(folder):
    """Apply the common measured/potential distinction to every field consumer."""
    folder=Path(folder);package=folder/'l2_field'
    shutil.copyfile(str(Path(__file__).with_name('forecast_layers.py')),str(package/'forecast_layers.py'))
    def patch(name,before,after):
        path=package/name;source=path.read_text()
        if source.count(before)!=1:raise ValueError('Forecast-layer staging: '+name)
        source=source.replace(before,after);compile(source,str(path),'exec');path.write_text(source)
    patch('field.py','from .prediction_support import prepare_tracks, size_knots',
        'from .prediction_support import prepare_tracks, size_knots\nfrom .forecast_layers import maximum as risk_maximum')
    patch('field.py','value = np.maximum(value, np.where(gap <= 0., 1., tail))',
        'value = np.maximum(value, risk_maximum(tr)*np.where(gap <= 0., 1., tail))')
    patch('contact.py','from .scalar_sat import box_gap',
        'from .scalar_sat import box_gap\nfrom .forecast_layers import hard_tracks')
    patch('contact.py','targets=[_track(track,field_dt) for track in field.tracks]',
        'targets=[_track(track,field_dt) for track in hard_tracks(field)]\n        proof["unobserved_velocity_prior_role"]="risk_cost_only; current_body_and_nominal_motion_retained"\n        proof["unobserved_velocity_prior_count"]=len(field.tracks)-len(targets)')
    patch('ranking_field_batch.py','import numpy as np',
        'import numpy as np\nfrom .forecast_layers import maximum as risk_maximum')
    patch('ranking_field_batch.py','self._grid = times.copy()',
        'self.ceiling = np.asarray([risk_maximum(t) for t in self.field.tracks])[:,None]\n        self._grid = times.copy()')
    patch('ranking_field_batch.py','return np.max(np.where(gap<=0.,1.,tail),axis=0)',
        'return np.max(self.ceiling*np.where(gap<=0.,1.,tail),axis=0)')
