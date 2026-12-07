"""Opt-in native fixture wrapper; never used by the current frozen queue."""
from pathlib import Path
import hashlib
import json
import os
import runpy
import sys

runtime=next(p for p in Path(__file__).resolve().parents if (p/'simulation/leaderboard').is_dir())
source=runtime/'experiments/risk_field_decision/scenario_diversity'
sys.path[:0]=[str(runtime),str(runtime/'simulation/leaderboard'),str(runtime/'simulation/scenario_runner'),
               str(source),str(Path(__file__).resolve().parent)]
if os.environ.get('DIVERSITY_FIXTURE_REVISION')!='PROJECTED_TRIGGER_LEGAL_SIGNAL_WAIT_V2':
    raise RuntimeError('Explicit shared fixture revision required')
from route_activation import install
install()
from legal_signal_wait import install as install_signal_wait
install_signal_wait()
trial=Path(os.environ['DIVERSITY_TRIAL'])
(trial/'fixture_revision_identity.json').write_text(json.dumps(dict(
    revision='PROJECTED_TRIGGER_LEGAL_SIGNAL_WAIT_V2',
    activation_sha256=hashlib.sha256(Path(__file__).with_name('route_activation.py').read_bytes()).hexdigest(),
    wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    native_entry_sha256=hashlib.sha256((source/'native_entry.py').read_bytes()).hexdigest(),
    signal_wait_sha256=hashlib.sha256(Path(__file__).with_name('legal_signal_wait.py').read_bytes()).hexdigest(),
    signal_geometry_sha256=hashlib.sha256(Path(__file__).with_name('signal_geometry.py').read_bytes()).hexdigest(),
    scope='Shared activation and legal red/yellow wait excluded from blocked timer; full route and safety criteria retained; no algorithm gain attribution.'),indent=2)+'\n')
runpy.run_path(str(source/'native_entry.py'),run_name='__main__')
