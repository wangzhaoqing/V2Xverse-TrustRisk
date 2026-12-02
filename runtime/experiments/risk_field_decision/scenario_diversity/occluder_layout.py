"""Preserve an occlusion while keeping the pedestrian crossing corridor open."""
import hashlib
import json
import os
from pathlib import Path


def fix(scenarios):
    records=[]
    for group in scenarios:
        for scenario in group:
            if type(scenario).__name__!='DynamicObjectCrossing':continue
            walker=scenario.transform;prop=scenario.transform2
            forward=scenario._reference_waypoint.transform.get_forward_vector()
            before=dict(x=prop.location.x,y=prop.location.y,z=prop.location.z)
            separation=((prop.location.x-walker.location.x)*forward.x+
                        (prop.location.y-walker.location.y)*forward.y)
            if abs(separation)<2.5:
                # The inherited stop-at-junction helper may clamp the +10m
                # and +12m spawn requests to the same road endpoint. Keep
                # the kiosk toward the approaching ego, outside the crossing
                # corridor, instead of physically pinning the pedestrian.
                delta=-2.5-separation
                prop.location.x+=delta*forward.x
                prop.location.y+=delta*forward.y
            records.append(dict(class_name=type(scenario).__name__,previous_prop=before,
                prop=dict(x=prop.location.x,y=prop.location.y,z=prop.location.z),
                pedestrian=dict(x=walker.location.x,y=walker.location.y,z=walker.location.z),
                previous_longitudinal_separation_m=separation,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Evaluation scene layout only. Kiosk remains toward approaching ego and retains occlusion; no planner/ego control access.'))
    (Path(os.environ['DIVERSITY_TRIAL'])/'occluder_layout.json').write_text(json.dumps(records,indent=2)+'\n')
