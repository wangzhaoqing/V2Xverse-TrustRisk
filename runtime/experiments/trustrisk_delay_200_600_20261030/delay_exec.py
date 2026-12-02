"""Read-only evaluator entry receipt; native physics and scoring remain unchanged."""
import hashlib,json,os,runpy
from pathlib import Path

def audit(folder,environment):
    folder=Path(folder);spec=json.loads((folder/'DELAY_RUNTIME_SPEC.json').read_text(encoding='utf8'))
    method=environment.get('TRUSTRISK_METHOD_LABEL');raw=environment.get('TRUSTRISK_RSU_DELAY_S')
    if method not in spec['methods'] or raw not in ['0.2','0.6']:raise ValueError('Unregistered delay/method at actual evaluator entry')
    expected=dict(TRUSTRISK_METHOD_LABEL=method,TRUSTRISK_ENABLED='1',TRUSTRISK_MODE='perception',TRUSTRISK_RECOVERY_CANDIDATE='1' if method=='M2' else '0',TRUSTRISK_RSU_DELAY_S=raw)
    actual={k:environment.get(k) for k in expected}
    if actual!=expected:raise ValueError('Frozen method backend environment mismatch')
    checked={}
    for name,h in spec['fixed_modules'].items():
        if not (folder/name).is_file():
            # Formal offline evaluators are retained in the runtime, not copied into the model agent folder.
            if name in ['formal_metrics.py','event_completion.py']:continue
            raise ValueError('Missing staged fixed module: '+name)
        digest=hashlib.sha256((folder/name).read_bytes()).hexdigest()
        if digest!=h:raise ValueError('Staged fixed module changed: '+name)
        checked[name]=digest
    receipt=dict(version=spec['version'],method=method,configured_delay_s=float(raw),actual_environment=actual,verified_fixed_modules=checked,
        controller_retuned=False,scope='Application RSU queue configured at evaluator start; realized queue age and frame-derived AoI separately logged')
    (folder/'delay_execution_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');return receipt

def main():
    folder=Path(__file__).resolve().parent;audit(folder,os.environ)
    print('[DELAY_ROBUSTNESS] actual_evaluator_environment verified',flush=True)
    runpy.run_path(str(folder/'native_terminal.py'),run_name='__main__')
if __name__=='__main__':main()
