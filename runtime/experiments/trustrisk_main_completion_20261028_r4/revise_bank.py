"""Data-derived prospective bank; physical calibration traces only, no method scores."""
import copy,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'methods'))
from motion import lengths,sample
from build_candidates import clip


def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2),encoding='utf8')
def at(rows,field,value,output):
    for a,b in zip(rows,rows[1:]):
        if a[field]<=value<=b[field] and b[field]>a[field]:
            u=(value-a[field])/(b[field]-a[field]);return a[output]+u*(b[output]-a[output])
    raise ValueError('Calibration station/time outside measured coast')


def build():
    entries=[];facts=[]
    old=read(HERE/'CANDIDATE_BANK_PARENT.json')
    for entry in old:
        c=read(HERE/entry['file']);family=c['family'];index=int(c['candidate_id'].split('_')[1][1:])-1;variant=entry['variant'];slot=entry['slot']
        if family=='ULT':
            folder=HERE/'calibration_sources'/('ULT_H'+str(index+1).zfill(2)+'_A')
            trace=[json.loads(x) for x in (folder/'frames.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
            active=[r for r in trace if not r['staging']];oldcase=read(folder/'site.json')
            first=next(r for r in active if r['target_motion_commanded'])
            ego_time=at(active,'ego_s',oldcase['conflict_ego_s'],'elapsed');target_trip=at(active,'target_s',oldcase['conflict_target_s'],'elapsed')-first['elapsed']
            desired_release_time=ego_time-target_trip+(.10 if variant=='A' else .30)
            c['target_release_ego_s']=at(active,'elapsed',desired_release_time,'ego_s')
            facts.append(dict(candidate_id=c['candidate_id'],ego_coast_crossing_s=ego_time,target_measured_trip_s=target_trip,derived_release_elapsed_s=desired_release_time,release_ego_s=c['target_release_ego_s'],method_scores_used=False))
        elif family=='IVI':
            remaining=4.2+.1*index;start=c['conflict_target_s']-remaining
            c['target_path']=clip(c['target_path'],start);c['conflict_target_s']-=start
            c['target_release_ego_s']=c['conflict_ego_s']-(16.+.2*index+(1. if variant=='B' else 0.))
            c['construction_prefix_m']=10.
            # Keep the original independent reference action rule/hold distance.
        elif family=='CUT':
            original=read(HERE/'methods/cases'/(slot+'.json'));start=.2*index+(0. if variant=='A' else .6)
            c['ego_path']=clip(original['ego_path'],start) if start else copy.deepcopy(original['ego_path'])
            c['conflict_ego_s']=original['conflict_ego_s']-start;c['post_turn_gate_ego_s']=original['post_turn_gate_ego_s']-start
            c['cut']=copy.deepcopy(original['cut']);c['cut']['merge_end_ego_s']-=start
        else:
            # A is exactly the preceding B physical motion; reuse its evidence.
            original=read(HERE/'candidate_bank'/('RTV_H'+str(index+1).zfill(2)+'_B.json'))
            c=copy.deepcopy(original)
            if variant=='B':
                c['target_speed_mps']=4.;c['target_release_ego_s']=c['conflict_ego_s']-(9.5+.2*index)
            else:c['reuse_physical_source']='RTV_H'+str(index+1).zfill(2)+'_B'
        cid=family+'_J'+str(index+1).zfill(2)+'_'+variant;c['candidate_id']=cid;c['case_id']=cid
        c['ego_route']=c['ego_path'][::10]
        if c['ego_route'][-1]!=c['ego_path'][-1]:c['ego_route'].append(c['ego_path'][-1])
        c['case_revision']='JOINT_MEASURED_TIMING_CLEARANCE_V2';c['calibrated_level']=None;c['requested_level']=None
        c['prospective_replaces']=slot;c['formal_qualified']=False
        name='revised_bank/'+cid+'.json';write(HERE/name,c)
        entries.append(dict(candidate_id=cid,family=family,slot=slot,variant=variant,file=name,sha256=hashlib.sha256((HERE/name).read_bytes()).hexdigest()))
    write(HERE/'CANDIDATE_BANK.json',entries);write(HERE/'MEASURED_BANK_DERIVATION.json',facts)
    return entries

if __name__=='__main__':print('Prospective candidates:',len(build()))
