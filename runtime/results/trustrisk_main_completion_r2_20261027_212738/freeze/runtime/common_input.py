"""Method-independent RSU packet loss and actual fusion-boundary receipts."""
import json,os
from pathlib import Path

def filter_packets(data,elapsed,window):
 active=window is not None and elapsed is not None and window[0]<=elapsed<window[1]
 return ([] if active else data),active

def install(agent):
 if getattr(agent,'_recovery_receipt_installed',False):return
 original=agent.infer.get_action_from_list_inter
 def call(*args,**kwargs):
  if args:raise RuntimeError('Common receipt requires named fusion inputs')
  expected=getattr(agent,'_recovery_input_expected',None)
  if expected is None or expected['step']!=agent.step:raise RuntimeError('Missing current input delivery record')
  rsu=kwargs['rsu_data_raw'];ego=kwargs['car_data_raw']
  actual=sum(x is not None for x in rsu)
  if actual!=expected['delivered_packets']:raise RuntimeError('Fusion-boundary RSU count mismatch')
  record=dict(expected,actual_rsu_packets=actual,ego_packets=sum(x is not None for x in ego),method=os.environ['TRUSTRISK_METHOD_LABEL'],ego_unchanged_by_injector=True,layer='actual get_action_from_list_inter call',completed=False)
  path=Path(os.environ['TRUSTRISK_RSU_TRACE']);path=path.with_name(path.stem.replace('_timing','')+'_common_input.jsonl')
  # A begin record survives an inference failure.
  with path.open('a') as f:f.write(json.dumps(record)+'\n')
  result=original(**kwargs)
  record['completed']=True
  with path.open('a') as f:f.write(json.dumps(record)+'\n')
  return result
 agent.infer.get_action_from_list_inter=call;agent._recovery_receipt_installed=True
