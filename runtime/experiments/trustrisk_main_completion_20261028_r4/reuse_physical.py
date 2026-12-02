"""Independent map reanalysis of unchanged RTV motion, preserving old failures."""
import sys,shutil
from pathlib import Path
from suite_io import read,write,sha,files,verify
HERE=Path(__file__).resolve().parent


def equivalent(a,b):
    keys=['family','opendrive_sha256','ego_blueprint','target_blueprint','ego_path','target_path','ego_speed_mps','target_speed_mps',
        'turn_speed_mps','turn_range_s','target_release_ego_s','target_start_delay_s','ego_start_delay_s','reference_hold_ego_s',
        'conflict_ego_s','conflict_target_s','post_turn_gate_ego_s','initial_velocity_setup','approach_protocol','post_merge_deceleration','target_hold']
    return all(a.get(k)==b.get(k) for k in keys)


def import_physical(previous,out,state,bank):
    sys.path.insert(0,str(HERE/'risk_runtime'));from physical_review import saved
    for entry in bank:
        case=read(out/entry['file']);source=case.get('reuse_physical_source')
        if not source:continue
        for mode in ['coast','reference']:
            key='phy_'+case['candidate_id']+'_'+mode+'_r0'
            if key in state['records']:continue
            old=previous/('phy_'+source+'_'+mode+'_r0')
            if not equivalent(read(old/'site.json'),case):raise ValueError('RTV motion/control inputs changed; cannot reuse physics')
            report=saved(old,case)
            required='TARGET_CONTACT_WITH_DELAYED_REFERENCE' if mode=='coast' else 'CLEAN_DELAYED_REFERENCE'
            if not report['execution_complete'] or report['risk_outcome']!=required:raise ValueError('Prior RTV cannot satisfy corrected physical review')
            folder=out/'reused_physical'/key
            shutil.copytree(old,folder,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(folder/'report.json',folder/'original_report.json');shutil.copyfile(folder/'site.json',folder/'original_site.json')
            write(folder/'site.json',case);write(folder/'report.json',report)
            write(folder/'MAP_REANALYSIS.json',dict(source=str(old),source_report_sha256=sha(old/'report.json'),same_physical_inputs=True,
                original_report_preserved=True,raw_surface_queries_modified=False,independent_controls_replayed=True,new_carla_runs=0))
            state['records'][key]=dict(stage=folder.relative_to(out).as_posix(),report_file='report.json',report=report,files=files(folder))
    sys.path.pop(0);write(out/'state.json',state)
