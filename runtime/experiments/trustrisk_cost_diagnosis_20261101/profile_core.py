import shutil
from pathlib import Path
from artifact_io import read, write, sha, verify


def select_jobs(matrix):
    jobs = []
    for family in ['GHO', 'ULT', 'IVI', 'CUT', 'RTV']:
        matching = [r for r in matrix if r['family'] == family and r['method'] == 'M1' and r['condition'] == 'C0' and r['risk_label'] == 'BOUNDARY']
        if not matching: raise ValueError('Missing fixed boundary stratum')
        first = matching[0]
        for method in ['M1', 'M2']:
            source = next(r for r in matrix if r['candidate_id'] == first['candidate_id'] and r['method'] == method and r['condition'] == 'C0')
            jobs.append(dict(source, profile_only=True))
    return jobs


def build_runtime(source, destination, helper):
    source = Path(source); destination = Path(destination); helper = Path(helper)
    old = read(source/'MANIFEST.sha256.json'); verify(source, old)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns('__pycache__'))
    prepare = (destination/'prepare_methods.py').read_text(encoding='utf8')
    marker = "    target=out/'tr_rsu_agent.py';target.write_text(s,encoding='utf8');py_compile.compile(str(target),doraise=True)"
    if prepare.count(marker) != 1: raise ValueError('Frozen prepare marker changed')
    addition = "    s='import timing_runtime\\n'+s\n    timer_marker='        speed_probe.install(self)\\n'\n    if s.count(timer_marker)!=1:raise ValueError('Timer install point changed')\n    s=s.replace(timer_marker,timer_marker+'        timing_runtime.install(self)\\n')\n    for timer_name in ['timing_runtime.py','decision_timing.py','diagnostic_step.py']:shutil.copyfile(HERE/timer_name,out/timer_name)\n"
    prepare = prepare.replace(marker, addition+marker)
    (destination/'prepare_methods.py').write_text(prepare, encoding='utf8')
    runner = (destination/'run_method_cell.py').read_text(encoding='utf8')
    marker = "    if hashlib.sha256((out/'tr_rsu_agent.py').read_bytes()).hexdigest()!=expected_agent:raise RuntimeError('Generated agent differs from accepted server receipt')"
    if runner.count(marker) != 1: raise ValueError('Frozen agent guard changed')
    runner = runner.replace(marker, "    from timing_runtime import audit_agent\n    audit_agent(out/'tr_rsu_agent.py',expected_agent)")
    (destination/'run_method_cell.py').write_text(runner, encoding='utf8')
    for name in ['timing_runtime.py', 'decision_timing.py', 'diagnostic_step.py']: shutil.copyfile(helper/name, destination/name)
    changed = [n for n, h in old.items() if sha(destination/n) != h]
    if set(changed) != {'prepare_methods.py', 'run_method_cell.py'}: raise ValueError('Unexpected frozen runtime change')
    write(destination/'TIMING_RUNTIME_DERIVATION.json', dict(changed_original_files=changed, original_manifest_sha256=sha(source/'MANIFEST.sha256.json'),
        scope='Observation-only temporary runtime; no scene, evaluator, model, M1/M2 or recovery source changes', original_agent_sha256='655cfde8a12fafc8cda30007c6b6e8f5f91319f187b118e53786299068def42e'))
    write(destination/'MANIFEST.sha256.json', {p.relative_to(destination).as_posix(): sha(p) for p in sorted(destination.rglob('*')) if p.is_file() and p.name != 'MANIFEST.sha256.json' and '__pycache__' not in p.parts})
    return destination
