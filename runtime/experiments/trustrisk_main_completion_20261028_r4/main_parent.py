"""Exact source receipt binding, no recovery reruns or retrospective tuning."""
import sys,shutil,copy
from pathlib import Path
from suite_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent

def route_ancestor(previous):
    return previous.parent/read(HERE/'MAIN_PARENT.json')['route_ancestor']['directory']

def verify_parent(previous,root):
    binding=read(HERE/'MAIN_PARENT.json')
    for name,h in binding['pins'].items():
        if sha(previous/name)!=h:raise ValueError('Prior receipt changed: '+name)
    ancestor=route_ancestor(previous)
    verify(ancestor,binding['route_ancestor']['pins'])
    if Path(read(previous/'state.json')['lock']['previous']).resolve()!=ancestor.resolve():raise ValueError('Route ancestor differs from pinned parent lineage')
    verify(previous,read(previous/'EVIDENCE.sha256.json'))
    if read(previous/'formal_recovery/summary.json')['completed']!=90:raise ValueError('Recovery seal incomplete')
    sys.path.insert(0,str(HERE/'methods'));from run_check import snapshot
    if snapshot(root)!=read(HERE/'PARENT_BINDING.json')['source_model_identity']:raise ValueError('Original source/weights changed')

def import_records(previous,out,state):
    source=read(previous/'state.json');state['parent_verified']=source['parent_verified']
    binding=read(HERE/'MAIN_PARENT.json');ancestor=route_ancestor(previous)
    verify(ancestor,binding['route_ancestor']['pins'])
    (out/'published_routes').mkdir(exist_ok=True)
    for rel in binding['route_ancestor']['pins']:shutil.copyfile(ancestor/rel,out/'published_routes'/Path(rel).name)
    write(out/'UPSTREAM_ROUTE_REUSE.json',dict(source=str(ancestor),pins=binding['route_ancestor']['pins'],actors_spawned=0,model_runs=0))
    for key,value in source['records'].items():
        if not key.startswith('risk_'):continue
        report=value['report']
        if not report.get('execution_complete'):raise ValueError('Incomplete prior risk report: '+key)
        write(out/'reused_risk_reports'/(key+'.json'),report)
        state['records'][key]=dict(stage='reused_risk_reports',report_file=key+'.json',report=report,source_receipt=str(previous/value['stage']))
    expected=set(read(HERE/'MAIN_PARENT.json')['accepted_slots'])
    if set(source['main_replacements'])!=set(binding['accepted_parent_slots']):raise ValueError('Accepted replacement set differs from sealed parent')
    state['main_replacements']={}
    corrected=[]
    for parent_slot,original_value in source['main_replacements'].items():
        slot=binding['slot_corrections'].get(parent_slot,parent_slot);value=copy.deepcopy(original_value)
        path=value['case_file'];target=out/path;target.parent.mkdir(parents=True,exist_ok=True)
        bank=next(v for v in read(HERE/'SEALED_BANK.json') if v['slot']==slot)
        original_case=read(previous/path);newcase=read(HERE/bank['file'])
        if parent_slot!=slot:
            expected_case=dict(original_case,prospective_replaces=slot)
            if newcase!=expected_case:raise ValueError('Slot correction changed executable case parameters')
            if newcase['source_case_sha256']!=sha(HERE/'methods/cases'/(slot+'.json')):raise ValueError('Corrected slot differs from original source case')
            saved=out/'original_slot_cases'/Path(path).name;saved.parent.mkdir(exist_ok=True)
            shutil.copyfile(previous/path,saved)
            value['proof']['source_slot']=slot
            corrected.append(dict(candidate_id=newcase['candidate_id'],old_slot=parent_slot,new_slot=slot,original_case_sha256=sha(previous/path),new_case_sha256=bank['sha256'],changed_case_fields=['prospective_replaces'],new_carla_runs=0))
        elif sha(previous/path)!=bank['sha256']:raise ValueError('Accepted case differs from sealed bank')
        shutil.copyfile(HERE/bank['file'],target)
        state['main_replacements'][slot]=value
    if set(state['main_replacements'])!=expected:raise ValueError('Corrected replacement mapping incomplete')
    write(out/'SLOT_BINDING_CORRECTION.json',dict(source=str(previous),cases=corrected,original_plan=read(HERE/'SLOT_BINDING_CORRECTION.json'),methods_retuned=False,new_carla_runs=0))
    # Physical actors, paths and timing are unchanged for this reserve. The
    # reference-only native-lane endpoint continuation is validated separately.
    ph=source['records']['heldout_physical']
    if ph['report']['physical_repeat_qualified_count']!=1:raise ValueError('Reserved physical qualification missing')
    shutil.copytree(previous/'heldout_physical',out/'heldout_physical',ignore=shutil.ignore_patterns('__pycache__'))
    from suite_io import files
    state['records']['heldout_physical']=dict(stage='heldout_physical',report_file='summary.json',
        report=ph['report'],files=files(out/'heldout_physical'),source_receipt=str(previous/'heldout_physical'))
    write(out/'SEALED_REPLACEMENT_REUSE.json',dict(parent_pins=read(HERE/'MAIN_PARENT.json'),
        accepted_slots=sorted(expected),new_runs=0,heldout_physical_runs_reused=8,
        reference_completion_control_changed_only_after_original_physical_terminal=True))
    if any(state['records']['risk_GHO_Q05_r'+str(i)]['report']['risk_outcome']!='TARGET_CONTACT_WITH_DELAYED_REFERENCE' for i in range(3)):raise ValueError('Q05 repeat seal incomplete')
    write(out/'RECOVERY_90_REUSE.json',dict(source=str(previous/'formal_recovery'),summary_sha256=sha(previous/'formal_recovery/summary.json'),completed=90,new_carla_runs=0,methods_retuned=False))
    (out/'formal_recovery').mkdir(exist_ok=True);shutil.copyfile(previous/'formal_recovery/summary.json',out/'formal_recovery/summary.json')
    for name in ['selected_reserved.json','RESERVED_SELECTION.json','heldout_history.json']:shutil.copyfile(previous/name,out/name)
    write(out/'RESERVED_PROVENANCE.json',dict(source=str(previous),geometry_sha256=sha(previous/'selected_reserved.json'),history_selected_before_first_probe=True,
        prior_invalid_initialization_retained=True,new_layout_search=False,method_results_used=False,scope='Same reserved geometry; raw shoulder query gaps checked against exact pinned OpenDRIVE, no actor relocation'))
    return read(previous/'RECOVERY_QUALIFICATION_MERGED.json')
