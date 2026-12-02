"""Replay recorded elevation failures on the original public OpenDRIVE map."""
import argparse
import collections
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

import carla
import numpy as np

from road_grade import build_grade
from stage_grade import stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    root = next(p for p in folder.parents if (p/'simulation/leaderboard').is_dir())
    sys.path.insert(0,str(root/'simulation/leaderboard'))
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(str(folder/'l2_field'),str(Path(tmp)/'l2_field'))
        stage(tmp)
        sys.path.insert(0,tmp)
        from l2_field.driving_surface import _body_grid, _lookup, _RawCounter, _check_body_queries
        from l2_field.route_corridor import RouteCorridor
        corridor = RouteCorridor((folder/'navigation_route.json').read_bytes(),(folder/'Town05_geometry.xodr').read_bytes())
        m = carla.Map('Town05',(folder/'Town05_geometry.xodr').read_text())
        # This evidence is one terminal snapshot, not thousands of independent observations.
        row = json.loads(subprocess.check_output(['tail','-1',str(folder/'field_frames.jsonl')]))
        rejected = [r for r in row['candidates'] if r['gate']=='driving_surface']
        first = rejected[0]['rejection']['physical']
        x,y,z,rx,ry,fx,fy = first['own_pose_basis']
        pose = carla.Transform(carla.Location(x=x,y=y,z=z))
        man = NS(_current_timestamp=row['now'],_lane_type_is_driving=lambda wp:wp.lane_type==carla.LaneType.Driving,
            _make_carla_location=lambda x,y,z:carla.Location(x=x,y=y,z=z))
        grade = build_grade(man,m,pose)
        assert grade is not None
        counter = _RawCounter(m)
        counter.grade = grade
        counts = collections.Counter()
        cache = {}
        for candidate in rejected:
            for role in ('physical','tracking_effective'):
                failure = candidate['rejection'][role].get('failure')
                if not failure:
                    continue
                result,_,_ = _lookup(man,m,counter,cache,failure['world_xy'],z)
                key = 'no_driving' if not result['driving'] else 'height_pass' if result['z_error_m']<=.5 else 'height_failure'
                counts[(failure['reason'],key)] += 1
        # Exercise the real point cache and its positive-hit fast path with the
        # same XY, Z and shared cache across slope, flat, and restored contexts.
        witness=next(r['rejection']['physical']['failure']['world_xy'] for r in rejected
                     if (r['rejection']['physical'].get('failure') or {}).get('reason')=='wrong_driving_surface_elevation')
        point=np.asarray([witness])
        fresh={}
        test=lambda:_check_body_queries(man,m,counter,fresh,point,z)
        on=test()
        counter.grade=None
        off=test()
        counter.grade=grade
        again=test()
        assert on['failure'] is None and on['query_cache_hits']==0
        assert off['failure']['reason']=='wrong_driving_surface_elevation' and off['query_cache_hits']==0
        assert again['failure'] is None and again['query_cache_hits']==1
        proof = None
        # Recheck *all* physical/inflated body grids, including poses past the old failure.
        # A raw map miss is treated conservatively as a failure in this offline test.
        for candidate in sorted((r for r in rejected if abs(r['shift']) < .1 and r['speed']>=1.),key=lambda r:r['cost']):
            traces = {}
            for role in ('physical','tracking_effective'):
                certificate = candidate['rejection'][role]
                extent = np.asarray(certificate['checked_extent'])
                checks = queries_checked = 0
                max_error = 0.
                ok = True
                corridor._grade = grade
                for sx,sy,angle in certificate['local_poses']:
                    # Reproduce manager._local_to_world input/output float32 conversions.
                    sx,sy = map(float,np.asarray([sx,sy],dtype=np.float32))
                    center = np.array([x+rx*sx+fx*sy,y+ry*sx+fy*sy],dtype=np.float32).astype(float)
                    heading = np.array([rx,ry])*math.sin(angle)+np.array([fx,fy])*math.cos(angle)
                    heading /= np.linalg.norm(heading)
                    _,queries,_ = _body_grid(np.array(center),heading,extent)
                    checks += 1
                    for xy in queries:
                        result,_,_ = _lookup(man,m,counter,cache,xy,z)
                        queries_checked += 1
                        if not result['driving'] or result['z_error_m']>.5:
                            ok = False
                            break
                        max_error=max(max_error,result['z_error_m'])
                    if ok and not np.all(corridor.covered(queries,z)):
                        ok=False
                    if not ok:
                        break
                traces[role] = dict(ok=ok,poses_checked=checks,queries_checked=queries_checked,
                    maximum_height_residual_m=max_error)
            if all(item['ok'] for item in traces.values()):
                proof=dict(path=candidate['path'],speed=candidate['speed'],traces=traces)
                break
        # A steep/teleported origin may not change the original height reference.
        assert build_grade(man,m,carla.Transform(carla.Location(x=x,y=y,z=z+5))) is None
        foreign = NS(road_id=999,section_id=grade.section,lane_id=grade.lane,is_junction=False)
        assert grade.expected(foreign,(x+10,y)) == z
        assert grade.expected_array((999,grade.section,grade.lane),np.array([0.]),np.array([[x,y]])) == z
        report=dict(step=row['step'],original_chosen_speed=row['speed'],rejected_driving_surface=len(rejected),
            repeated_first_failure_counts={'/'.join(k):n for k,n in counts.items()},
            point_cache_slope_flat_slope_verified=True, complete_spatial_recheck=proof, scope='Recorded native inputs, map-only offline recheck. Native closed-loop and full command-prefix tests still required.')
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
