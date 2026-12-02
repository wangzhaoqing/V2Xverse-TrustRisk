import hashlib,json,tarfile,time
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def files(p):return {f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file() and '__pycache__' not in f.parts and f!=p/'EVIDENCE.sha256.json' and not f.name.endswith('.tar.gz')}
def verify(p,hashes):
    p=Path(p).resolve()
    for n,h in hashes.items():
        f=(p/n).resolve()
        if p not in f.parents or not f.is_file() or sha(f)!=h:raise ValueError('Missing/changed evidence: '+n)
def archive(out):
    omitted=[p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() and any(x.endswith('_native_points') for x in p.parts)]
    write(out/'BUNDLE_SCOPE.json',dict(excluded_raw_point_files=omitted,raw_retained_on_server=True))
    write(out/'EVIDENCE.sha256.json',files(out))
    target=Path(str(out)+'_review_'+time.strftime('%Y%m%d_%H%M%S')+'.tar.gz')
    with tarfile.open(str(target),'x:gz') as t:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.tar.gz') and not any(x.endswith('_native_points') for x in p.parts):
                t.add(str(p),arcname=out.name+'/'+p.relative_to(out).as_posix())
    return target
