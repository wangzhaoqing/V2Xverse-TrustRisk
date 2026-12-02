"""Replay candidate first-hold geometry against archived actual 50 ms bodies."""
import sys, math, json, hashlib, argparse
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def body_polygon(branches, extent, tick):
    poses=np.asarray([b['local_poses'][tick*10] for b in branches])
    heading=np.stack((np.sin(poses[:,2]),np.cos(poses[:,2])),axis=1)
    right=np.stack((heading[:,1],-heading[:,0]),axis=1)
    signs=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    points=np.vstack([poses[:,:2]+a*extent[0]*heading+b*extent[1]*right for a,b in signs])
    support=np.vstack([points+signs[i]*(.01*tick) for i in range(4)])
    return support[ConvexHull(support).vertices]

def signed_edge_distance(points,poly):
    # Negative for strictly interior samples. For outside points measure true Euclidean
    # distance to polygon, agreeing with the frozen audit for its nonzero violations.
    edges=np.roll(poly,-1,axis=0)-poly
    norms=np.linalg.norm(edges,axis=1)
    signed=[]
    for point in points:
        residual=point-poly
        distances=np.cross(edges,residual)/norms
        if np.min(distances)>=0:
            signed.append(-float(np.min(distances)))
        else:
            fractions=np.clip(np.sum(residual*edges,axis=1)/(norms*norms),0.,1.)
            signed.append(float(np.min(np.linalg.norm(residual-fractions[:,None]*edges,axis=1))))
    return max(signed)

def run(folder,just_one):
    comparison=folder/'comparison.json'
    original=json.loads(comparison.read_text())['progressive']['prior_execution_prefix_hull']
    intervals={v['step']:v for v in original['intervals'] if not just_one or v['step']==496}
    base=folder/'run'
    scenes_path,=base.glob('*_scene.jsonl')
    controls_path,=base.glob('*_applied_control.jsonl')
    scenes={r['frame']:r['ego'] for r in map(json.loads,scenes_path.open())}
    controls={r['frame']:r for r in map(json.loads,controls_path.open())}
    frames_path=base/'field_frames.jsonl'
    report=dict(case=folder.parent.name,condition=folder.name,source_sha256={p.name:digest(p) for p in (comparison,controls_path,scenes_path,frames_path)},intervals_checked=0,carryover_intervals=0,ticks_checked=0,old_failures=[],new_failures=[],counterexample=None)
    for row in map(json.loads,frames_path.open()):
        step=row['step']
        if step not in intervals:
            continue
        if row['gate']=='selected':
            choice=row['candidates'][row['selected_candidate_index']]
        elif row['gate']=='field_emergency':
            choice=row['emergency_candidate']
        else:
            assert row['gate']=='handoff'
            choice=row['handoff']['candidate']
        p=choice['execution_prefix']
        m=p['model']
        rec=intervals[step]
        frame=rec['decision_frame'];own=p['own_state'];pose=own['actor_transform']
        assert m['input_sha256']==rec['model_input_sha256'] and own['world_frame']==frame
        request=dict(m['request'],prior_applied_throttle=controls[frame-1]['returned_controls'][0]['throttle'])
        new=generate_prefixes(request)
        assert new['branches'][:30]==m['branches']
        changed=len(new['branches'])>30
        report['carryover_intervals']+=int(changed)
        report['intervals_checked']+=1
        ticks=[]
        for tick in range(1,1+rec['checked_ticks']):
            ego=scenes[frame+tick]
            center=(np.array([ego['x']-pose['x'],ego['y']-pose['y']])).dot(np.asarray(own['planar_basis_world_xy']).T)
            angle=math.radians((ego['yaw']-pose['yaw']+180.)%360.-180.)
            f=np.array([math.sin(angle),math.cos(angle)])
            r=np.array([f[1],-f[0]])
            corners=[center+a*ego['ex']*f+b*ego['ey']*r for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))]
            old=signed_edge_distance(corners,body_polygon(m['branches'],row['physical_ego_extent'],tick))
            after=signed_edge_distance(corners,body_polygon(new['branches'],row['physical_ego_extent'],tick)) if changed else old
            status=dict(step=step,frame=frame+tick,t=tick*.05,old_signed_outside_m=old,new_signed_outside_m=after)
            ticks.append(status)
            if old>.001:report['old_failures'].append(status)
            if after>.001:report['new_failures'].append(status)
            report['ticks_checked']+=1
        assert abs(rec['maximum_outside_m']-max([0.]+[t['old_signed_outside_m'] for t in ticks]))<1e-8
        if step==496 and folder.parent.name=='GHO_Q08':
            report['counterexample']=dict(issued_command=m['request']['command'],previous_throttle=request['prior_applied_throttle'],ticks=ticks)
        if just_one:
            break
    assert report['intervals_checked']==len(intervals)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='new JSON receipt path (must not already exist)')
    parser.add_argument('--runtime',type=Path,default=Path(__file__).resolve().parents[3],
                        help='V2Xverse runtime containing the native recordings')
    parser.add_argument('--policy-dir',type=Path,
                        help='P22 policy directory containing l2_field (defaults to frozen P22 if available)')
    parser.add_argument('--one-step',action='store_true',help='limit replay to the failed GHO_Q08/C1 action')
    args=parser.parse_args()
    if args.output.exists():
        parser.error('output path already exists')
    runtime=args.runtime.resolve()
    research=runtime/'results/progressive_l2_20261117'
    frozen=research/'policies/p22'
    policy_dir=args.policy_dir or (frozen if frozen.is_dir() else runtime/'experiments/risk_field_decision/variants/progressive_l2')
    sys.path[:0]=[str(policy_dir.resolve()),str(runtime/'simulation/leaderboard')]
    from l2_field.execution_prefix import generate_prefixes, MODEL_CONTRACT
    if MODEL_CONTRACT!='rear_axle_command_body_prefix_propulsion_carryover_v2':
        parser.error('expected P22 propulsion carryover contract')
    source=Path(sys.modules[generate_prefixes.__module__].__file__)
    result=dict(scope='Offline same prior commands and actual traces; no replanning or native performance inference.',
                script_sha256=digest(Path(__file__)),model_sha256=digest(source),model_contract=MODEL_CONTRACT,
                source='l2_field/execution_prefix.py',tolerance_m=.001,endpoint_residual_m=.04,cases=[])
    cases=[('GHO_Q08','C1')] if args.one_step else [
        ('R3A_F01','C0'),('RTV_Q08','C0'),('CUT_Q01','C1'),('GHO_Q09','C1'),('GHO_Q09','C0'),('GHO_Q08','C1')]
    paths=[research/'trials/p21'/case/condition for case,condition in cases]
    for case in paths:
        result['cases'].append(run(case,args.one_step))
        last=result['cases'][-1]
        print(last['case'],last['condition'],last['intervals_checked'],last['ticks_checked'],last['carryover_intervals'],len(last['old_failures']),len(last['new_failures']),flush=True)
    result['total']={key:sum(case[key] for case in result['cases']) for key in ('intervals_checked','ticks_checked','carryover_intervals')}
    for key in ('old_failures','new_failures'):
        result['total'][key]=sum(len(case[key]) for case in result['cases'])
    with args.output.open('x') as destination:
        json.dump(result,destination,indent=2)
        destination.write('\n')
