"""Avoid copying hundreds of unselected geometries into healthy-step logs."""
import hashlib
import json
from pathlib import Path


def stage(folder):
    folder=Path(folder);path=folder/'l2_field/fast_round.py';source=path.read_text()
    edits=[
        ("row = dict(path=candidate.name, geometry=candidate.path.points.tolist(),\n                xy=candidate.waypoints.tolist(), speed=float(candidate.command_speed),",
         "row = dict(path=candidate.name, speed=float(candidate.command_speed),"),
        ("            row.update(gate='accepted', contact=contact, road=road, prepared_control=prepared)",
         "            row.update(gate='accepted', contact=contact, road=road, prepared_control=prepared,\n                geometry=candidate.path.points.tolist(),xy=candidate.waypoints.tolist(),\n                execution_bounds=[p.tolist() for p in candidate.execution_bounds])"),
        ("        data['gate'] = 'field_wait'",
         "        for row, (_, candidate) in zip(data['candidates'],pool):\n            row.update(geometry=candidate.path.points.tolist(),xy=candidate.waypoints.tolist())\n        data['gate'] = 'field_wait'"),
        ("        self.fixed_route_corridor()",
         "        data.update(previous_held_control=self._previous_held_control,\n            ego_speed_mps=float(manager._current_ego_speed),ego_extent=list(self._effective_extent))\n        self.fixed_route_corridor()")]
    nominal_accept="            row.update(gate='accepted', contact=contact, road=road, prepared_control=prepared,\n                xy=candidate.waypoints.tolist(),execution_bounds=[candidate.waypoints.tolist()]*2)"
    if source.count(nominal_accept)==1:
        edits[1]=(nominal_accept,nominal_accept.replace('prepared_control=prepared,',
            'prepared_control=prepared,geometry=candidate.path.points.tolist(),'))
    if not all(source.count(before)==1 for before,_ in edits):
        return dict(applied=False,reason='Logging layout changed; original computation retained')
    before=hashlib.sha256(source.encode()).hexdigest()
    for old,new in edits:source=source.replace(old,new)
    compile(source,str(path),'exec');path.write_text(source)
    receipt=dict(applied=True,before_sha256=before,after_sha256=hashlib.sha256(source.encode()).hexdigest(),
        effect='Defer unselected geometry list conversion; keep complete chosen action and all failed-search geometries',
        trajectory_generation_and_ranking_unchanged=True)
    (folder/'trace_compute.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
