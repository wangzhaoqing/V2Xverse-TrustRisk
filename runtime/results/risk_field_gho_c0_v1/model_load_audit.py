"""Log successful torch.load file identities without rewriting checkpoint selection."""
import hashlib,json,os
from pathlib import Path
import torch
_original=torch.load
_seen={}
def logged(*args,**kwargs):
    result=_original(*args,**kwargs)
    source=args[0] if args else kwargs.get('f')
    if isinstance(source,(str,os.PathLike)):
        path=Path(source).resolve();key=str(path)
        if key not in _seen:
            h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
            _seen[key]=h.hexdigest()
        trace=Path(os.environ['TRUSTRISK_RSU_TRACE']);out=trace.with_name(trace.stem.replace('_timing','')+'_model_loads.jsonl')
        with out.open('a') as f:f.write(json.dumps(dict(path=key,sha256=_seen[key],status='torch.load_returned',scope='File load identity; not proof every tensor was used'))+'\n')
    return result
torch.load=logged
