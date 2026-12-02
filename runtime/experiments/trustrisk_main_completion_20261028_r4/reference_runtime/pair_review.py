"""Identity checks and descriptive paired outcomes; no causal/safety pass."""

def validate_reference(here,root,reference,sha):
 if len(reference['cells'])!=30:raise RuntimeError('Expected all 30 historical M2 cells')
 for name,digest in reference['source'].items():
  if sha(root/name)!=digest:raise RuntimeError('M2 source/config identity differs: '+name)
 for name,digest in reference['common_runtime'].items():
  if sha(here/name)!=digest:raise RuntimeError('Shared runtime differs from M2: '+name)
 for cid,digest in reference['cases'].items():
  if sha(here/'cases'/(cid+'.json'))!=digest:raise RuntimeError('Case differs from M2: '+cid)
 from pathlib import Path
 for path,digest in reference['models']:
  if sha(Path(path))!=digest:raise RuntimeError('Checkpoint differs from M2: '+path)


def complete_matrix(cells,history,error):
 return dict(planned_revision_cells=len(cells),complete_revision_cells=sum(c['status']=='METHOD_EVIDENCE_COMPLETE' for c in cells),cells=cells,error=error,scenario_revision='ULT_ARRIVAL_WINDOW_DEV1',same_scenario_comparison=False,scope='New timing candidate: do not combine with historical four-method matrix. No automatic safety or interaction pass.',G0_G1='NOT_APPROVED',formal_runs=0)
