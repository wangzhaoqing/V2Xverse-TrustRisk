"""Compare observed levels and completion, without dropping failed trials."""
import argparse
import json
from pathlib import Path


def summarize(folder):
    rows=0
    counts={level:0 for level in range(4)}
    transitions=0
    l3_entries=0
    previous=None
    path=folder/'decision_hud.jsonl'
    if path.exists():
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                level=row.get('level')
                if level not in counts:continue
                rows+=1;counts[level]+=1
                if level!=previous:
                    transitions+=int({level,previous}=={0,2})
                    l3_entries+=int(level==3)
                previous=level
    actual_durations={level:count*.05 for level,count in counts.items()}
    temporal=[]
    path=folder/'level_transitions.jsonl'
    if path.exists():
        with path.open() as stream:
            temporal=[json.loads(line) for line in stream]
    early_release=[]
    clear_since=None
    for row in temporal:
        if row['raw_level']==0:
            if clear_since is None:clear_since=row['now']
            if row['transition']=='continuous_clear_release' and row['now']-clear_since<2.999:
                early_release.append(row)
        else:clear_since=None
    path=folder/'result.json'
    result=json.loads(path.read_text()) if path.exists() else {}
    return dict(folder=str(folder),native_status=result.get('native_status','RUNNING'),
        safe_complete_interaction=result.get('safe_complete_interaction'),
        collision_count=result.get('collision_count'),stopped_seconds=result.get('stopped_seconds'),
        observed_seconds=rows*.05,level_seconds=actual_durations,
        l3_entries=l3_entries,l0_l2_direct_transitions=transitions,
        clearance_observation_decisions=sum(r['transition']=='l2_clearance_observation' for r in temporal),
        temporal_decision_count=len(temporal),
        clearance_releases=sum(r['transition']=='continuous_clear_release' for r in temporal),
        emergency_preserved_decisions=sum(r['transition']=='emergency_preserved' for r in temporal),
        certified_l3_to_l2_hold_decisions=sum(r['transition']=='certified_stopped_l2_wait' for r in temporal),
        premature_l2_exit_count=len(early_release),
        scope='Same-frame20Hz native HUD; decision transitions checked in simulation time; incomplete runs are provisional')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=[summarize(folder) for folder in args.folders]
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:args.output.write_text(text)
    else:print(text)
