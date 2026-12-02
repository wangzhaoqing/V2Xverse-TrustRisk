"""Prospective finite bank. No tested-method scores or ranking are read."""
import copy,hashlib,json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'methods'))
from motion import lengths,sample

SLOTS=[('ULT',x) for x in ['ULT_Q11','ULT_Q12','ULT_Q13']]+[('IVI',x) for x in ['IVI_Q03','IVI_Q04','IVI_M20_C']]+[('CUT',x) for x in ['CUT_Q11','CUT_Q12','CUT_Q13']]+[('RTV',x) for x in ['RTV_Q11','RTV_Q12']]

def clip(path,start):
    arc=lengths(path)
    if not 0<=start<arc[-1]-1:raise ValueError('Invalid prospective path clip')
    point=next((dict(q) for q,s in zip(path,arc) if abs(s-start)<1e-7),None)
    return [point if point is not None else sample(path,arc,start)]+[dict(q) for q,s in zip(path,arc) if s>start+1e-7]

def bank():
    result=[];indices={}
    for family,slot in SLOTS:
        index=indices.get(family,0);indices[family]=index+1
        for variant in ['A','B']:
            c=json.loads((HERE/'methods/cases'/(slot+'.json')).read_text(encoding='utf8'));base=copy.deepcopy(c)
            extra=0. if variant=='A' else 1.5
            ego_start=target_start=0.;initial_target=0.
            if family=='ULT':
                ev,tv=7.+.2*index,8.
                release=c['conflict_ego_s']-(28.5+.5*index+extra)
            elif family=='IVI':
                ev,tv=8.5,5.
                target_start=c['conflict_target_s']-(7.+.15*index)
                release=c['conflict_ego_s']-(18.+.4*index+extra)
            elif family=='CUT':
                # Begin fully in the adjacent lane with the entire merge ahead.
                # The preceding moving approach is retained for input warmup.
                ego_start=2.+.2*index-(.5 if variant=='B' else 0.)
                ev,tv=8.5,6.;initial_target=tv;release=0.
            else:
                ev,tv=5.5+.2*index,2.
                release=c['conflict_ego_s']-(8.+.2*index+(.75 if variant=='B' else 0.))
            c['ego_speed_mps']=ev
            if family in ['ULT','RTV']:c['turn_speed_mps']=ev
            if ego_start:c['ego_path']=clip(c['ego_path'],ego_start)
            if target_start:c['target_path']=clip(c['target_path'],target_start)
            c['conflict_ego_s']-=ego_start;c['conflict_target_s']-=target_start;c['post_turn_gate_ego_s']-=ego_start
            if c.get('turn_range_s'):c['turn_range_s']=[max(0.,s-ego_start) for s in c['turn_range_s']]
            if 'reference_hold_ego_s' in c:c['reference_hold_ego_s']-=ego_start
            c['ego_route']=c['ego_path'][::10]
            if c['ego_route'][-1]!=c['ego_path'][-1]:c['ego_route'].append(c['ego_path'][-1])
            c['target_speed_mps']=tv;c['target_release_ego_s']=release;c['target_start_delay_s']=0.;c['ego_start_delay_s']=0.
            c.pop('online_contract',None);c['alignment_revision']='INITIAL_ENCOUNTER_STATE_V1'
            if family=='CUT':c['cut']['merge_end_ego_s']-=ego_start
            cid=family+'_H'+str(index+1).zfill(2)+'_'+variant;c['candidate_id']=cid;c['case_id']=cid
            c['initial_velocity_setup']=dict(version='INITIAL_ENCOUNTER_STATE_V1',ego_mps=ev,target_mps=initial_target,apply_after_settling_tick=40,
                scope='One declared pre-trial velocity initialization after stable placement; no active-frame velocity/position reset or continuous speed clamp')
            c['prospective_replaces']=slot;c['calibrated_level']=None;c['requested_level']=None;c['formal_qualified']=False
            c['development_intent']='Independent high-urgency calibration candidate; HIGH only after repeated evidence, never assigned by intent'
            c['source_case_sha256']=hashlib.sha256((HERE/'methods/cases'/(slot+'.json')).read_bytes()).hexdigest()
            c['case_revision']='FINITE_STABLE_APPROACH_BANK_V1'
            c['approach_protocol']=dict(version='MEASURED_STABLE_APPROACH_V1',minimum_samples=20,world_step_s=.05,minimum_speed_fraction=.8,maximum_speed_range_mps=1.,scope='Independent calibration references require a measured1s moving approach before target release, or before CUT merge; proactive method slowing remains a valid outcome')
            result.append(dict(slot=slot,family=family,variant=variant,case=c))
    return result

if __name__=='__main__':
    out=HERE/'candidate_bank';out.mkdir(exist_ok=True);entries=[]
    for r in bank():
        p=out/(r['case']['candidate_id']+'.json');p.write_text(json.dumps(r['case'],indent=2),encoding='utf8')
        entries.append(dict(slot=r['slot'],family=r['family'],variant=r['variant'],candidate_id=r['case']['candidate_id'],file=p.relative_to(HERE).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (HERE/'CANDIDATE_BANK.json').write_text(json.dumps(entries,indent=2),encoding='utf8');print('22 prospective candidates; 11 fixed replacement slots; no scores read')
