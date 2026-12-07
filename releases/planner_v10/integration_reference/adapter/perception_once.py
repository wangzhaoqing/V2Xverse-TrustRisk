"""Remove the unused duplicate perception pass after observing equal outputs.

The originally used second forward/postprocess remains untouched. The first
result was overwritten without being consumed. Two nonempty, bit-equal live
comparisons enable skipping that unused work for this inference instance.
"""
import ast
import inspect
import json
import os
from pathlib import Path
import textwrap
import cProfile
import pstats
from functools import wraps

import torch
import numpy as np

KEYS = ('pred_box_tensor','pred_score','gt_box_tensor')


def clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value,np.ndarray):return value.copy()
    if isinstance(value, dict):
        return {k:clone(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [clone(v) for v in value]
    return value


def equal(a,b):
    if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor):
        return bool(torch.equal(a,b))
    if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):return bool(np.array_equal(a,b))
    if isinstance(a,dict) and isinstance(b,dict):
        return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a is None and b is None if a is None or b is None else a==b


def nonempty(value):
    if isinstance(value,torch.Tensor):return value.numel()>0
    if isinstance(value,np.ndarray):return value.size>0
    if isinstance(value,dict):return any(nonempty(v) for v in value.values())
    if isinstance(value,(list,tuple)):return any(nonempty(v) for v in value)
    return False


def before(infer,batch):
    state = getattr(infer,'_perception_once_state',None)
    if state is None:
        state = dict(enabled=False,equal_nonempty_batches=0,skipped_forwards=0,disabled=False)
        infer._perception_once_state=state
    if state['enabled']:
        state['skipped_this_cycle']=True
        state['skipped_forwards']+=1
        return None
    state['skipped_this_cycle']=False
    from opencood.tools.inference_utils import inference_intermediate_fusion_multiclass
    result=inference_intermediate_fusion_multiclass(batch,infer.perception_model,
        infer.perception_dataloader,online_eval_only=True)
    if state['disabled']:return None
    return clone({k:result[k] for k in KEYS})


def after(infer,unused,used,step):
    state=infer._perception_once_state
    if unused is not None and not state['disabled']:
        match=equal(unused,{k:used[k] for k in KEYS})
        if not match or infer.perception_model.training:
            state.update(enabled=False,disabled=True,reason='Live duplicate results differ or model is training')
        elif nonempty(unused['pred_box_tensor']):
            state['equal_nonempty_batches']+=1
            state['enabled']=state['equal_nonempty_batches']>=2
    if unused is not None or state['skipped_forwards']%50==0:
        folder=Path(os.environ['DIVERSITY_TRIAL'])
        path=folder/'perception_compute.json'
        draft=path.with_suffix('.tmp')
        draft.write_text(json.dumps(dict(state,step=step,
            method='Skip overwritten first inference; preserve used second inference and original postprocessing',
            model_passes_this_cycle=1 if state['skipped_this_cycle'] else 2,
            original_model_passes_per_decision=2),indent=2)+'\n')
        draft.replace(path)


def install_type(cls):
    if getattr(cls,'_perception_once_installed',False):return
    original=cls.get_action_from_list_inter
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    body=tree.body[0].body
    first=None;second=None
    for i,node in enumerate(body):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='infer_result' for t in node.targets):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='inference_intermediate_fusion_multiclass':
                first=i
            elif first is not None and isinstance(node.value,ast.Dict):
                second=i;break
    if first is None or second is None:raise RuntimeError('Duplicate perception layout changed')
    body[first]=ast.parse('_unused_perception = _once_before(self, batch_data_perception)').body[0]
    body.insert(second+1,ast.parse('_once_after(self, _unused_perception, infer_result, step)').body[0])
    ast.fix_missing_locations(tree)
    namespace=dict(original.__globals__,_once_before=before,_once_after=after)
    exec(compile(tree,'<single_used_perception_pass>','exec'),namespace)
    optimized = namespace['get_action_from_list_inter']
    @wraps(optimized)
    def measured(infer,*args,**kwargs):
        step = kwargs.get('step',args[2] if len(args)>2 else -1)
        if step<64 or getattr(infer,'_compute_profile_written',False):
            return optimized(infer,*args,**kwargs)
        profile = cProfile.Profile()
        profile.enable()
        try:
            return optimized(infer,*args,**kwargs)
        finally:
            profile.disable()
            with (Path(os.environ['DIVERSITY_TRIAL'])/'actual_inference_profile.txt').open('w') as stream:
                pstats.Stats(profile,stream=stream).sort_stats('cumtime').print_stats(45)
            infer._compute_profile_written=True
    cls.get_action_from_list_inter=measured
    cls._perception_once_installed=True
