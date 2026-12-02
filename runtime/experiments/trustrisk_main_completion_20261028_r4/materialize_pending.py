"""The native IVI prefix is retained verbatim; no repeated map construction."""
import shutil
from pathlib import Path
from suite_io import read,write,sha,verify
HERE=Path(__file__).resolve().parent

def materialize(world,carla,out):
    out=Path(out);manifest=out/'CANDIDATE_BANK.json'
    if manifest.exists():
        entries=read(manifest);verify(out,{e['file']:e['sha256'] for e in entries});return entries
    entries=[]
    for item in read(HERE/'SEALED_BANK.json')+read(HERE/'PENDING_BANK.json'):
        source=HERE/item['file']
        if sha(source)!=item['sha256']:raise ValueError('Prospective case identity changed')
        target=out/'candidate_bank'/source.name;target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,target)
        entries.append(dict(item,file=target.relative_to(out).as_posix(),sha256=sha(target)))
    write(manifest,entries)
    write(out/'BANK_CONSTRUCTION.json',dict(constructed=len(entries),pending=len(read(HERE/'PENDING_BANK.json')),sealed_replacements=len(read(HERE/'SEALED_BANK.json')),
        native_IVI_prefix_reconstructed=False,actors_spawned=0,model_runs=0,errors=[],selected_by_method_results=False))
    return entries
