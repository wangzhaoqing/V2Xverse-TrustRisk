import hashlib,json,os
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');os.replace(str(temp),str(path))

def evidence(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.suffix!='.pyc' and '__pycache__' not in p.parts and not any(x.endswith('_native_points') for x in p.parts)}

def verify(folder,files):
    folder=Path(folder).resolve()
    if not files:raise ValueError('Empty evidence manifest')
    for n,h in files.items():
        p=(folder/n).resolve()
        if folder not in p.parents or not p.is_file() or sha(p)!=h:raise ValueError('Evidence changed: '+n)
