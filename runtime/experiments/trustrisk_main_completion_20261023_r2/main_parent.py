"""Exact source receipt binding, no recovery reruns or retrospective tuning."""
import sys,shutil
from pathlib import Path
from suite_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent

def verify_parent(previous,root):
    binding=read(HERE/'MAIN_PARENT.json')
    for name,h in binding['pins'].items():
        if sha(previous/name)!=h:raise ValueError('Prior receipt changed: '+name)
    verify(previous,read(previous/'EVIDENCE.sha256.json'))
    if read(previous/'formal_recovery/summary.json')['completed']!=90:raise ValueError('Recovery seal incomplete')
    sys.path.insert(0,str(HERE/'methods'));from run_check import snapshot
    if snapshot(root)!=read(HERE/'PARENT_BINDING.json')['source_model_identity']:raise ValueError('Original source/weights changed')

def import_records(previous,out,state):
    source=read(previous/'state.json');state['parent_verified']=source['parent_verified']
    for key,value in source['records'].items():
        if not key.startswith('risk_'):continue
        report=value['report']
        if not report.get('execution_complete'):raise ValueError('Incomplete prior risk report: '+key)
        write(out/'reused_risk_reports'/(key+'.json'),report)
        state['records'][key]=dict(stage='reused_risk_reports',report_file=key+'.json',report=report,source_receipt=str(previous/value['stage']))
    if any(state['records']['risk_GHO_Q05_r'+str(i)]['report']['risk_outcome']!='TARGET_CONTACT_WITH_DELAYED_REFERENCE' for i in range(3)):raise ValueError('Q05 repeat seal incomplete')
    write(out/'RECOVERY_90_REUSE.json',dict(source=str(previous/'formal_recovery'),summary_sha256=sha(previous/'formal_recovery/summary.json'),completed=90,new_carla_runs=0,methods_retuned=False))
    (out/'formal_recovery').mkdir(exist_ok=True);shutil.copyfile(previous/'formal_recovery/summary.json',out/'formal_recovery/summary.json')
    for name in ['selected_reserved.json','RESERVED_SELECTION.json','heldout_history.json']:shutil.copyfile(previous/name,out/name)
    write(out/'RESERVED_PROVENANCE.json',dict(source=str(previous),geometry_sha256=sha(previous/'selected_reserved.json'),history_selected_before_first_probe=True,
        prior_invalid_initialization_retained=True,new_layout_search=False,method_results_used=False,scope='Same reserved geometry; raw shoulder query gaps checked against exact pinned OpenDRIVE, no actor relocation'))
    return read(previous/'RECOVERY_QUALIFICATION_MERGED.json')
