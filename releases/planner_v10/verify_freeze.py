import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
e=json.loads((p/'FREEZE.json').read_text())['policy_sha256']
a={str(f.relative_to(p/'policy')):hashlib.sha256(f.read_bytes()).hexdigest() for f in (p/'policy').rglob('*.py')}
assert a==e, 'Frozen policy mismatch'
print('V10 verified:',len(a),'modules')
