"""Three prospective map-derived layouts, selected by history before dynamics."""
import copy,hashlib,json,math,sys,xml.etree.ElementTree as ET
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'methods'))

def layouts():
    road=ET.parse(str(HERE/'Town05_geometry.xodr')).getroot().find("road[@id='34']")
    geometries=road.findall('planView/geometry')
    def point(station,t=-8.75):
        g=next(g for g in geometries if float(g.get('s'))-1e-8<=station<=float(g.get('s'))+float(g.get('length'))+1e-8)
        u=station-float(g.get('s'));h=float(g.get('hdg'));x=float(g.get('x'));y=float(g.get('y'));child=list(g)[0]
        if child.tag=='line':x+=u*math.cos(h);y+=u*math.sin(h)
        else:
            k=float(child.get('curvature'));x+=(math.sin(h+k*u)-math.sin(h))/k;y-=(math.cos(h+k*u)-math.cos(h))/k;h+=k*u
        return dict(x=x-t*math.sin(h),y=-(y+t*math.cos(h)),z=0.,yaw=math.degrees(-h))
    template=json.loads((HERE/'heldout_runtime/cases/GHO_LAYOUT_01.json').read_text(encoding='utf8'))
    for rank,station in enumerate([150.,180.,210.],1):
        c=copy.deepcopy(template);origin=point(station);old=template['origin'];angle=math.radians(origin['yaw']-old['yaw'])
        def moved(p):
            x=p['x']-old['x'];y=p['y']-old['y'];q=dict(p)
            q.update(x=origin['x']+x*math.cos(angle)-y*math.sin(angle),y=origin['y']+x*math.sin(angle)+y*math.cos(angle),yaw=p.get('yaw',old['yaw'])+origin['yaw']-old['yaw']);return q
        start=max(1.,station-45.);end=min(275.,station+45.)
        c['ego_path']=[point(start+i*.5) for i in range(int((end-start)/.5)+1)]
        from motion import lengths,sample
        arc=lengths(c['ego_path']);conf=lengths(c['ego_path'][:int(round((station-start)/.5))+1])[-1]
        c['ego_route']=c['ego_path'][::10]+[c['ego_path'][-1]];c['target_path']=[moved(p) for p in template['target_path']];c['occluder']=moved(template['occluder']);c['origin']=origin
        c.update(conflict_ego_s=conf,reference_hold_ego_s=conf-8.,post_turn_gate_ego_s=conf+5.,source_layout_details=dict(road=34,ego_lane=-3,road_station=station,selection_rank=rank),minimum_distance_to_indexed_events_m=None)
        pose=sample(c['ego_path'],arc,conf+18.);a=math.radians(pose['yaw']);c['rsu_camera']=dict(x=pose['x']-3.9*math.sin(a),y=pose['y']+3.9*math.cos(a),z=7.)
        c['construction_revision']='READ_ONLY_ROAD34_ARC_BANK_V1';c['source_layout_sha256']=hashlib.sha256(json.dumps(c['source_layout_details'],sort_keys=True).encode()).hexdigest()
        c['geometry_changes']=['Map-derived fixed road34 stations150/180/210; first history-eligible rank selected before any dynamic probe; no alternative after physical or model outcomes']
        yield c

def choose(root,out):
    from suite_io import read,write
    from history_check import check_history
    trials=[];folder=Path(out)/'reserved_candidates';folder.mkdir(exist_ok=True)
    for rank,c in enumerate(layouts(),1):
        path=folder/('rank'+str(rank)+'.json');write(path,c);audit=check_history(root,out,path);write(folder/('history'+str(rank)+'.json'),audit)
        trials.append(dict(rank=rank,eligible=audit['eligible_for_reserved_probe'],conflict_xy=audit['conflict_xy'],near_count=len(audit['near_executed_layouts'])))
        if audit['eligible_for_reserved_probe']:
            write(Path(out)/'heldout_history.json',audit);write(Path(out)/'RESERVED_SELECTION.json',dict(trials=trials,selected_rank=rank,dynamic_outcomes_used=False,backup_after_dynamic_failure=False));return c
    write(Path(out)/'RESERVED_SELECTION.json',dict(trials=trials,selected_rank=None,dynamic_outcomes_used=False));return None
