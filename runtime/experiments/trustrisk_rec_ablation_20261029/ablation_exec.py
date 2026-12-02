"""Audit actual evaluator environment; no physics, controls or score changes."""
import hashlib,json,os,runpy
from pathlib import Path

def audit(folder,environment):
    folder=Path(folder);spec=json.loads((folder/'ABLATION_VARIANT.json').read_text(encoding='utf8'))
    expected={'TRUSTRISK_METHOD_LABEL':'M2','TRUSTRISK_ENABLED':'1','TRUSTRISK_MODE':'perception','TRUSTRISK_RECOVERY_CANDIDATE':'0'}
    actual={k:environment.get(k) for k in expected}
    if actual!=expected:raise ValueError('Ablation backend environment mismatch')
    module_sha=hashlib.sha256((folder/'recovery_candidate.py').read_bytes()).hexdigest()
    if spec['variant']!='M2_NO_REC_CAND_V5' or module_sha!=spec['recovery_candidate_sha256']:raise ValueError('Ablation module identity mismatch')
    result=dict(variant=spec['variant'],actual_environment=actual,recovery_candidate_sha256=module_sha,
        module_bytes_changed=False,append_gate_selection_hooks_enabled=False,
        scope='REC_CAND_V5 install disabled at evaluator process start; other native decision/recovery behavior is retained')
    (folder/'ablation_execution_receipt.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

def main():
    folder=Path(__file__).resolve().parent;audit(folder,os.environ)
    print('[REC_CAND_V5_ABLATION] actual_evaluator_environment=disabled verified',flush=True)
    runpy.run_path(str(folder/'native_terminal.py'),run_name='__main__')

if __name__=='__main__':main()
