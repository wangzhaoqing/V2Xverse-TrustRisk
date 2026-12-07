"""Stage into a disposable candidate package, never edit a frozen parent."""
from pathlib import Path
import shutil


def stage(folder):
    package=Path(folder)/'l2_field'
    shutil.copyfile(str(Path(__file__).with_name('motion_support.py')),str(package/'motion_support.py'))
    def patch(name,before,after):
        path=package/name;s=path.read_text()
        if s.count(before)!=1:raise ValueError('staging mismatch '+name+' '+before[:60])
        path.write_text(s.replace(before,after))
    patch('contact.py','from .scalar_sat import box_gap',
          'from .scalar_sat import box_gap\nfrom .motion_support import size_knots, size_at, size_bound')
    patch('contact.py','return dict(xy=xy, knots=np.arange(len(xy))*field_dt, size=size,',
          'return dict(xy=xy, knots=np.arange(len(xy))*field_dt, size=size, sizes=size_knots(track),')
    patch('contact.py',"enclosing,target['size']))", "enclosing,size_bound(target,start,end)))")
    patch('contact.py',"model['extent'],target['size']))", "model['extent'],size_at(target,t)))")
    patch('projection_contact.py','import numpy as np','import numpy as np\nfrom .motion_support import size_bound')
    patch('projection_contact.py',"length, width = target['size']", 'length, width = size_bound(target,start,end)')
    patch('prefix_contact.py','from .contact import _support_max, _track',
          'from .contact import _support_max, _track\nfrom .motion_support import size_bound')
    patch('prefix_contact.py',"enclosing,target['size']))", "enclosing,size_bound(target,start,end)))")
    patch('field.py','import numpy as np','import numpy as np\nfrom .motion_support import augment, size_knots')
    patch('field.py',"            sizes = track['extent']", "            sizes = track['extent']\n            size_knots(track)")
    patch('field.py',"            l_obj, w_obj = tr['extent']", """            l_obj, w_obj = tr['extent']
            if tr.get('extent_knots') is not None:
                values = size_knots(tr)
                l_obj, w_obj = [np.interp(t, knots, values[:, i]) for i in range(2)]""")
    patch('field.py',"extent=list(extent), geometry=geometry, age=float(pred.age))", """extent=list(extent), geometry=geometry, age=float(pred.age),
                           hits=int(tracked.hits) if tracked is not None else 0)""")
    patch('field.py','return OccupancyField(tracks, dt)', 'return OccupancyField([augment(t, dt) for t in tracks], dt)')
    patch('ranking_field_batch.py',"        self._prepare(times)", """        if any(t.get('extent_knots') is not None for t in self.field.tracks):
            return self.field.query(x,y,times,heading,length,width)
        self._prepare(times)""")
    # Native assembly consumes actual tracker configuration, not hard-coded EMA.
    patch('field.py','from .motion_support import augment, size_knots','from .motion_support import prepare_tracks, size_knots')
    patch('field.py','hits=int(tracked.hits) if tracked is not None else 0)',
          'hits=int(tracked.hits) if tracked is not None else 0, velocity_momentum=float(tracker.velocity_momentum))')
    patch('field.py',"hits=int(m.get('hits',0))))", "hits=int(m.get('hits',0)), velocity_momentum=float(m['velocity_momentum'])))")
    patch('field.py','[augment(t, dt) for t in tracks]','prepare_tracks(tracks, dt)')
    patch('risk_planner.py',"        if level!=2 and not self.active:\n            return None", """        motion_preflight=None
        if level<2 and not self.active:
            from .motion_support import preflight
            try:motion_preflight=preflight(self,selected)
            except (ValueError,KeyError,AttributeError,RuntimeError) as error:
                motion_preflight=dict(required=True,reason='motion_support_unavailable',error=str(error))
            if motion_preflight['required']:
                level=2
        if level!=2 and not self.active:
            return None""")
    patch('risk_planner.py',"        self.frame=data\n        try:", "        data['motion_support_preflight']=motion_preflight\n        self.frame=data\n        try:")
    # Apply prospective corrected motion before source ROI pruning, but retain
    # raw values in modes so the single field assembly owns the correction.
    def root_patch(name,before,after):
        path=Path(folder)/name;s=path.read_text()
        if s.count(before)!=1:raise ValueError('root staging mismatch '+name)
        path.write_text(s.replace(before,after))
    root_patch('risk_field.py','    hits: int = 1','    hits: int = 1\n    velocity_momentum: float = .65')
    root_patch('live_policy.py',"self.boxes[source][r['track_id']], r['hits']))",
               "self.boxes[source][r['track_id']], r['hits'], self.trackers[source].velocity_momentum))")
    root_patch('risk_field.py','            if segment_hits(pos, pos + velocity * horizon, lower - pad, upper + pad):', """            from l2_field.motion_support import SPEED_BOUND_MPS
            momentum=float(u.velocity_momentum)
            if not 0.<=momentum<1. or not isinstance(u.hits,int) or u.hits<1:
                raise ValueError('Unverified source velocity support')
            factor=1.-momentum**(u.hits-1) if u.hits>=2 else 1.
            roi_velocity=velocity/factor
            roi_pos=pos+(roi_velocity-velocity)*age
            if u.hits==1:pad+=SPEED_BOUND_MPS*(age+horizon)
            if segment_hits(roi_pos, roi_pos + roi_velocity * horizon, lower - pad, upper + pad):""")
    root_patch('risk_field.py','confidence=u.confidence, age=age, sigma=sigma, hits=u.hits,',
               'confidence=u.confidence, age=age, sigma=sigma, hits=u.hits, velocity_momentum=momentum,')

    patch('field.py','dt*steps, manager._dynamic_stop_distance(manager._current_ego_speed))',
          'dt*steps, manager._dynamic_stop_distance(manager._current_ego_speed), retain_all=True)')
    root_patch('risk_field.py','def for_ego(self, now, origin, yaw, paths, horizon, braking_distance):',
               'def for_ego(self, now, origin, yaw, paths, horizon, braking_distance, retain_all=False):')
    root_patch('risk_field.py','if segment_hits(roi_pos, roi_pos + roi_velocity * horizon, lower - pad, upper + pad):',
               'if retain_all or segment_hits(roi_pos, roi_pos + roi_velocity * horizon, lower - pad, upper + pad):')
