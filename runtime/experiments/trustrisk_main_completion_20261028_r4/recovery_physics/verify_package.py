import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
expected=json.loads((p/'FILES.sha256').read_text())
for name,h in expected.items():
 f=p/name
 if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:raise SystemExit('Integrity mismatch: '+name)
print('Package integrity OK (%d files); NOT CARLA validation.'%len(expected))
