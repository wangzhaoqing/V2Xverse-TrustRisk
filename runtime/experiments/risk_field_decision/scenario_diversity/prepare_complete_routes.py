"""Publish longer same-event routes for explicit interaction completion."""
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from prepare_cases import trace
from select_routes import HERE,ROOT,GlobalRoutePlanner,GlobalRoutePlannerDAO,RouteParser,carla,locations,digest
from run_pairs import jobs,save


def main():
    road=carla.Map('Town05',(ROOT/'results/p26_junction_connector_20261127/policy/Town05_geometry.xodr').read_text()) if (ROOT/'results/p26_junction_connector_20261127/policy/Town05_geometry.xodr').exists() else carla.Map('Town05',(ROOT/'results/p26_junction_connector_20261127/cells/GHO_Q09/C0/P26_attempt_1/Town05_geometry.xodr').read_text())
    graph=GlobalRoutePlanner(GlobalRoutePlannerDAO(road,1.));graph.setup()
    shortlist=json.loads((HERE/'shortlist.json').read_text())['selected']
    result=[]
    for job in jobs():
        old=Path(job['cfg']);cfg=yaml.safe_load(old.read_text())
        parameters=cfg[job['family']][job['kind']]
        distances=[40.]
        for key,value in parameters.items():
            if key in ('start_distance','slow_vehicle_distance','first_vehicle_location','ego_vehicle_distance_driven',
                'ego_expected_driven_distance','ego_distance_to_drive','ego_post_distance_m'):
                try:distances.append(float(value))
                except (TypeError,ValueError):pass
        required=max(distances)+40. # actual actor support + exit and confirmation runway
        original=next(r for r in shortlist if r['scenario']==job['family'] and r['scenario_class']==job['kind'])
        scenario=json.loads((old.parent/'scenarios.json').read_text())
        change=None
        if job['kind']=='DynamicObjectCrossing':
            # The first annotated crossing is physically blocked: measured
            # walker command 3m/s but <0.6m travel in the original layout.
            # Use another native Scenario3 annotation, keeping adversary
            # speed, trigger distance and all crossing behavior unchanged.
            original=next(r for r in shortlist if r['scenario']=='Scenario3' and r['scenario_class']=='StationaryObjectCrossing')
            source=HERE/'prepared/Scenario3_StationaryObjectCrossing/scenarios.json'
            scenario=json.loads(source.read_text())
            job=dict(job,route_id=original['route_id'])
            change='Original Scenario3 crossing corridor physically blocked. Alternative original Scenario3 annotation; original failed activation retained. Crossing behavior and difficulty parameters unchanged.'
        if job['kind']=='HighRiskForcedCutIn':
            # Preserve the failed condition; use a separately declared valid
            # native straight-lane approach for this protocol revision.
            original=next(r for r in shortlist if r['scenario']=='Scenario2' and r['scenario_class']=='CutIn')
            source=HERE/'prepared/Scenario2_CutIn/scenarios.json'
            event=json.loads(source.read_text())['available_scenarios'][0]['Town05'][0]['available_event_configurations'][0]
            scenario={'available_scenarios':[{'Town05':[dict(scenario_type=job['family'],available_event_configurations=[event])]}]}
            job=dict(job,route_id=original['route_id'])
            change='Original approach crossed lanes/backtracked into guardrail before the event. Separate corrected native approach; original collisions retained.'
        route=next(r for r in ET.parse(str(ROOT/original['route'])).getroot().findall('route') if r.get('id')==original['route_id'])
        dense=trace(graph,locations(route))
        event=scenario['available_scenarios'][0]['Town05'][0]['available_event_configurations'][0]['transform']
        index=RouteParser.match_world_location_to_route(event,dense)
        if index is None:raise ValueError('Cannot match complete-route event '+job['case'])
        arc=np.r_[0.,np.cumsum([a[0].location.distance(b[0].location) for a,b in zip(dense,dense[1:])])]
        start=max(0,int(np.searchsorted(arc,max(0.,arc[index]-35.))))
        end=min(len(dense)-1,int(np.searchsorted(arc,arc[index]+required)))
        window=dense[start:end+1]
        extension=[]
        remaining=required-(arc[end]-arc[index])
        while remaining>1.:
            previous=window[-1][0]
            waypoint=road.get_waypoint(previous.location)
            choices=list(waypoint.next(2.))
            if not choices:break
            # Continuation is public route design, shared by both methods.
            chosen=min(choices,key=lambda w:abs((w.transform.rotation.yaw-previous.rotation.yaw+180)%360-180))
            length=chosen.transform.location.distance(previous.location)
            if length<.05:break
            window.append((chosen.transform,window[-1][1]))
            extension.append(dict(x=chosen.transform.location.x,y=chosen.transform.location.y,z=chosen.transform.location.z,
                choices=len(choices),road_id=chosen.road_id,lane_id=chosen.lane_id))
            remaining-=length
            if len(extension)>200:raise ValueError('Unbounded route extension')
        if remaining>3.:raise ValueError('Insufficient physical post-event support '+job['case'])
        directory=HERE/'complete_routes_open_crossing'/job['case'];directory.mkdir(parents=True,exist_ok=True)
        route_root=ET.Element('routes');node=ET.SubElement(route_root,'route',id=job['route_id'],town='Town05')
        keep=sorted({0,len(window)-1,*range(0,len(window),8),index-start})
        for i in keep:
            pose=window[i][0]
            ET.SubElement(node,'waypoint',dict(x=str(pose.location.x),y=str(pose.location.y),z=str(pose.location.z),
                yaw=str(pose.rotation.yaw),pitch=str(pose.rotation.pitch),roll=str(pose.rotation.roll)))
        ET.ElementTree(route_root).write(str(directory/'route.xml'),encoding='utf-8',xml_declaration=True)
        (directory/'scenarios.json').write_text(json.dumps(scenario,indent=2)+'\n')
        shutil.copyfile(str(old),str(directory/'scenario.yaml'))
        receipt=dict(protocol='COMPLETE_INTERACTION_V2',source_route=original['route'],source_route_id=original['route_id'],
            required_post_event_m=required,original_post_event_m=job.get('after_m'),
            actual_post_event_m=required-max(0.,remaining),completion='Actual behavior SUCCESS plus three seconds; native safety/blocked/timeout criteria remain active',
            public_route_extension=extension,approach_correction=change,
            original_prepared_files=job['files'])
        save(directory/'route_support.json',receipt)
        result.append(dict(job,cfg=str(directory/'scenario.yaml'),protocol='COMPLETE_INTERACTION_V2',
            files={str(p.relative_to(HERE)):digest(p) for p in (directory/'route.xml',directory/'scenarios.json',directory/'scenario.yaml')}))
    # Begin with a short crossing pilot, then all remaining classes exactly once.
    result.sort(key=lambda r:(r['kind']!='DynamicObjectCrossing',r['kind']!='ConstructionSetupCrossing',r['kind']))
    save(HERE/'complete_plan.json',result)
    print('Prepared',len(result),'complete-interaction configurations',flush=True)


if __name__=='__main__':main()
