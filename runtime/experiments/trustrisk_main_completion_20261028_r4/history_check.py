"""Read-only executed-layout index within this server project's results tree."""
import json,math,os
from pathlib import Path

def conflict(case):
    path=case.get('ego_path',[]);s=case.get('conflict_ego_s',case.get('conflict_s'))
    if path and isinstance(s,(float,int)):
        arc=0.
        for a,b in zip(path,path[1:]):
            d=math.hypot(a['x']-b['x'],a['y']-b['y'])
            if arc+d>=s and d>0:
                u=(s-arc)/d;return (a['x']+u*(b['x']-a['x']),a['y']+u*(b['y']-a['y']))
            arc+=d
    origin=case.get('origin') or case.get('intersection')
    if isinstance(origin,dict) and all(k in origin for k in ['x','y']):return (origin['x'],origin['y'])
    return None

def check_history(root,current,case_file):
    candidate=json.loads(Path(case_file).read_text(encoding='utf8'));point=conflict(candidate)
    records=[];unlocated=[];errors=[];scanned=0
    resultroot=Path(root)/'results';current=Path(current).resolve()
    if not resultroot.is_dir():errors.append('RESULTS_DIRECTORY_MISSING')
    for folder,dirs,names in os.walk(str(resultroot)):
        base=Path(folder)
        dirs[:]=[d for d in dirs if not d.endswith('_native_points') and d not in ('image','images','__pycache__') and (base/d).resolve()!=current]
        executed=any(n=='frames.jsonl' or n.endswith('_scene.jsonl') for n in names)
        if not executed:continue
        sources=[n for n in names if n in ('site.json','case.json')]
        for name in sources:
            scanned+=1
            try:
                c=json.loads((base/name).read_text(encoding='utf8'));p=conflict(c)
                if p is None:
                    unlocated.append(str((base/name).relative_to(root)));continue
                distance=math.hypot(p[0]-point[0],p[1]-point[1]) if point else None
                if distance is not None and distance<30.:
                    records.append(dict(file=str((base/name).relative_to(root)),candidate_id=c.get('candidate_id'),distance_m=distance))
            except Exception as exc:errors.append(dict(file=str(base/name),error=repr(exc)))
    return dict(candidate_id=candidate['candidate_id'],conflict_xy=point,executed_case_files_checked=scanned,
                near_executed_layouts=records,unlocated_executed_cases=unlocated,errors=errors,
                eligible_for_reserved_probe=point is not None and scanned>0 and not records and not errors and not unlocated,
                scope='Project results directory only; histories outside this tree are not certified unseen',
                new_geometry_inserted_into_formal_50=False)
