"""Compare candidate costs on real approach-to-deadlock decision frames."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np

from stage_center import stage


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)/'l2_field'
        shutil.copytree(str(args.trial/'l2_field'),str(dst))
        stage(tmp)
        sys.path.insert(0,str(dst))
        from terminal_centering import recovery_reference, centering_cost, center_distances
        evidence=[]
        eligibility=dict(accepted_original_only=0,skipped_terminal=0)
        with (args.trial/'field_frames.jsonl').open() as stream:
            for line in stream:
                d=json.loads(line)
                if d['step']>200:break
                if d.get('gate')!='selected' or not d.get('nominal_alignment'):continue
                original=recovery_reference(d)
                if original is not None:
                    eligibility['skipped_terminal']+=1
                    continue
                ref=recovery_reference(d,include_open_approach=True)
                if ref is None:continue
                cs=d['candidates']
                chosen=d['selected_candidate_index']
                costs=[]
                for i,c in enumerate(cs):
                    field=c['corridor']
                    eligible=(field.get('load')==0 and field.get('min_enclosing_sat_gap_m') is not None
                              and field['min_enclosing_sat_gap_m']>0)
                    pref=centering_cost(ref,c['xy']) if eligible else 0.
                    costs.append((c['cost']+pref,i))
                # A previously rejected candidate still fails. A ranked-only row has
                # no old certificate, so the new winner is a proposal for native testing.
                pool=[(k,i) for k,i in costs if cs[i]['gate'] in ('accepted','certified','ranked')]
                _,first=min(pool)
                safe=[(k,i) for k,i in costs if cs[i]['gate'] in ('accepted','certified')]
                _,known=min(safe)
                if len(safe)==1:eligibility['accepted_original_only']+=1
                def item(i):
                    c=cs[i]
                    return dict(index=i,shift=c['shift'],speed=c['speed'],old_gate=c['gate'],
                                path=c['path'],added_cost=costs[i][0]-c['cost'],
                                maximum_planned_center_error_m=float(center_distances(np.asarray(c['xy']),ref).max()))
                evidence.append(dict(step=d['step'],original=item(chosen),new_rank_leader=item(first),
                    best_among_previously_certified=item(known),
                    observed_lateral_error_m=d['nominal_alignment']['lateral_error_m']))
        row=dict(case=args.trial.parts[-3],gate_checks_unchanged=True,scope='Offline costs only; ranked-only trajectories require native certificates. No passage benefit claimed.',eligible_decisions=len(evidence),
            changed_rank_leaders=sum(e['original']['index']!=e['new_rank_leader']['index'] for e in evidence),
            smaller_proposed_shift=sum(abs(e['original']['shift'])>abs(e['new_rank_leader']['shift'])+.005 for e in evidence),
            old_certified_alternatives_with_different_rank=sum(e['original']['index']!=e['best_among_previously_certified']['index'] for e in evidence),
            eligibility=eligibility, observations=evidence)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(row,indent=2)+'\n')
        print({k:v for k,v in row.items() if k!='observations'})


if __name__=='__main__':main()
