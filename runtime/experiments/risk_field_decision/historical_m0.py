"""All available matched M0 records, descriptive only; never a tuning input."""
import argparse
import math
from pathlib import Path

from campaign import ROOT, save
from compare import read, rows, digest, summarize

CASES=('GHO_Q03','GHO_Q05','GHO_Q09','GHO_Q12')
REFERENCE=ROOT/'results/trustrisk_main_completion_r4_20261028_021930/formal_main'


def endpoint(folder,method,condition,historical):
    prefix=method+'_'+condition
    if historical:
        files=folder.glob('evaluator_diagnostic_*.json')
        audit=read(folder/'runtime_checks.json')
        checks=dict(runtime=all(audit['checks'].values()),
            trustrisk_disabled=audit['mode_audit']['expected']==['False','perception']
                and audit['mode_audit']['mode_verified'],
            formal_endpoint=read(folder/'formal_endpoint.json')['endpoint_complete'])
    else:
        files=Path(read(folder/'evaluator_process.json')['result_root']).rglob('results.json')
        checks=dict(summarize(folder)['checks'])
        if (folder/'single_source_audit.jsonl').exists():
            checks['exact_single_head']=all(all(r['equal'].values())
                for r in rows(folder/'single_source_audit.jsonl'))
    record,=[r for f in files for r in read(f)['_checkpoint']['records']]
    scene=rows(folder/(prefix+'_scene.jsonl'))
    from shapely.geometry import Polygon
    def body(s):
        cs,sn=math.cos(math.radians(s['yaw'])),math.sin(math.radians(s['yaw']))
        return Polygon([(s['x']+x*cs-y*sn,s['y']+x*sn+y*cs) for x,y in
            ((-s['ex'],-s['ey']),(s['ex'],-s['ey']),(s['ex'],s['ey']),(-s['ex'],s['ey']))])
    gaps=[body(r['ego']).distance(body(r['target'])) for r in scene if r['active'] and not r['staging']]
    infractions={k:len(v) for k,v in record['infractions'].items()}
    overlap=sum(r['sampled_obb_overlap'] for r in scene)
    return dict(folder=str(folder),checks=checks,evidence_ok=all(checks.values()),
        site_sha256=digest(folder/'site.json'),route_sha256=digest(folder/'navigation_route.json'),
        model_hashes=sorted({r['sha256'] for r in rows(folder/(prefix+'_model_loads.jsonl'))}),
        native_status=record['status'],route_pct=record['scores']['score_route'],
        game_s=record['meta']['duration_game'],infractions=infractions,overlap_frames=overlap,
        collisions=sum(infractions[k] for k in ('collisions_layout','collisions_pedestrian','collisions_vehicle')),
        min_active_body_gap_m=min(gaps) if gaps else None,
        safe_complete=all(checks.values()) and record['status']=='Completed'
            and record['scores']['score_route']==100 and not any(infractions.values()) and not overlap)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--candidate',default='p4');p.add_argument('--regression',type=Path,required=True)
    a=p.parse_args();a.out=a.out.resolve();a.regression=a.regression.resolve();pairs=[];missing=[]
    for case in CASES:
        for condition in ('C0','C1'):
            name=case+'_'+condition
            current=(a.regression if case in ('GHO_Q03','GHO_Q05') else a.out/a.candidate)/name
            old=REFERENCE/(case+'_M0_'+condition)
            if not (current/'evaluator_process.json').exists() or not old.exists():
                missing.append(name);continue
            m0=endpoint(old,'M0',condition,True);candidate=endpoint(current,'M2',condition,False)
            matched=all(m0[k]==candidate[k] for k in ('site_sha256','route_sha256','model_hashes'))
            matched=matched and bool(m0['model_hashes']) and m0['evidence_ok'] and candidate['evidence_ok']
            if not matched:raise ValueError('Historical M0 configuration/evidence mismatch: '+name)
            common=m0['safe_complete'] and candidate['safe_complete']
            pairs.append(dict(case=case,condition=condition,matched=matched,m0=m0,candidate=candidate,
                common_safe_complete=common,saved_game_s=m0['game_s']-candidate['game_s'] if common else None))
    common=[r for r in pairs if r['common_safe_complete']]
    report=dict(selection='Every available matched M0 for tested GHO Q03/Q05/Q09/Q12, C0/C1; fixed before reading validation outcomes',
        scope='Historical CoDriving + shared NAV_PP_V1 with TrustRisk disabled; not untouched native CoDriving; GHO family only',
        fresh_runs_added=0,planned=8,paired=len(pairs),missing=missing,
        m0_safe_complete=sum(r['m0']['safe_complete'] for r in pairs),
        candidate_safe_complete=sum(r['candidate']['safe_complete'] for r in pairs),
        common_safe_complete=len(common),
        common_game_s={k:sum(r[k]['game_s'] for r in common) for k in ('m0','candidate')},pairs=pairs)
    save(a.out/'historical_m0.json',report)
    print({k:v for k,v in report.items() if k!='pairs'})


if __name__=='__main__':main()
