"""Offline development path screen. Never a legal-surface or full-body certificate."""
import json
from pathlib import Path
from crosswalk_geometry import inside
from core import corners

def review(case, rows):
    raw_bad = sum(not all(r['target_surface']) for r in rows)
    if case['family'] != 'RTV':
        return dict(applicable=False, path_anomaly_frames=raw_bad,
                    raw_driving_query_anomaly_frames=raw_bad)
    mapped = json.loads((Path(__file__).parent/'MAPPED_CROSSWALK.json').read_text(encoding='utf8'))
    if case.get('map_sha256') != '7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851':
        raise ValueError('Unverified map for crosswalk review')
    if case.get('crosswalk') != mapped or case['target_path'] != mapped['target_path']:
        raise ValueError('Crosswalk geometry differs from pinned map extraction')
    bad = [r for r in rows if not inside(r['target'], mapped['polygon'])]
    body_bad = [r for r in rows if not all(inside(dict(x=x,y=y),mapped['polygon'])
                                         for x,y in corners(r['target']))]
    return dict(applicable=True, revision='MAPPED_TARGET_CENTER_DEV_V2',
        path_anomaly_frames=len(bad), raw_driving_query_anomaly_frames=raw_bad,
        center_outside_crosswalk_frames=[r['frame'] for r in bad],
        sampled_body_outside_paint_frames=len(body_bad),
        body_outside_target_s_range=[min(r['target_s'] for r in body_bad),
                                    max(r['target_s'] for r in body_bad)] if body_bad else None,
        max_target_cross_track_m=max((r['target_cross_track_m'] for r in rows),default=None),
        max_actor_height_difference_m=max((abs(r['target']['actor_z']-mapped['target_path'][0]['z'])
                                          for r in rows),default=None),
        legal_surface_review='PENDING', full_body_surface_approved=False,
        scope='Development centre-path screen only. Driving-only queries do not define bicycle crosswalk permission. '
              'Body outside paint is retained for review; no curb, swept-body, cycling-priority or G1 approval.')
