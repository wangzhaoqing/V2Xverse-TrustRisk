import json
import os
from pathlib import Path

def write(record):
    path=Path(os.environ['TRUSTRISK_RSU_TRACE']).with_name('tensor_diagnostics.jsonl')
    with path.open('a',encoding='utf8') as stream: stream.write(json.dumps(record,default=str)+'\n')

def shape(x):
    if hasattr(x,'shape'):
        r=dict(shape=list(x.shape),dtype=str(x.dtype))
        if hasattr(x,'device'):r['device']=str(x.device)
        if hasattr(x,'stride') and callable(x.stride):r['stride']=list(x.stride())
        if hasattr(x,'is_contiguous'):r['contiguous']=x.is_contiguous()
        return r
    return dict(type=type(x).__name__)

def install(agent,ego,rsu):
    import torch
    if not hasattr(agent,'_tensor_diagnostic_count'):agent._tensor_diagnostic_count=0
    if agent._tensor_diagnostic_count<8:
        write(dict(event='model_inputs',step=agent.step,ego_lidar=[shape(x.get('lidar')) if x else None for x in ego],rsu_lidar=[shape(x.get('lidar')) if x else None for x in rsu]))
        agent._tensor_diagnostic_count+=1
    if getattr(agent,'_tensor_hooks_installed',False):return
    agent._tensor_hooks_installed=True
    write(dict(event='environment',torch_version=torch.__version__,cuda_build=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(),
               capability=torch.cuda.get_device_capability(),
               tf32_matmul=getattr(torch.backends.cuda.matmul,'allow_tf32',None),
               tf32_cudnn=getattr(torch.backends.cudnn,'allow_tf32',None)))
    count=[0]
    def make_hook(name):
        def hook(module,inputs):
            if count[0]>=32:return
            count[0]+=1
            write(dict(event='linear_pre',name=name,inputs=[shape(x) for x in inputs],weight=shape(module.weight)))
        return hook
    for name,module in agent.infer.perception_model.named_modules():
        if isinstance(module,torch.nn.Linear):module.register_forward_pre_hook(make_hook(name))
