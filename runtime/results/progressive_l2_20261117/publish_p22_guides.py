"""Publish the six reviewed project guides after the real P22 default smoke."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import time

import check_release_parser as cli
import prepare_release_docs as docs
from p22_resources import save


HERE = docs.HERE
ROOT = docs.ROOT
PATCH = HERE / 'release_docs_p22.final.patch'
MANIFEST = PATCH.with_suffix('.patch.json')
RECEIPT = HERE / 'release/p22/validation.json'
VERIFICATION = RECEIPT.with_name('guides_verified.json')


def read(path):
    return json.loads(path.read_text())


def git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], check=True,
                          stdout=subprocess.PIPE).stdout


def remaining(root, entries):
    pending = []
    for name, entry in entries.items():
        path = root / name
        if path.resolve() != path or not path.is_file():
            raise ValueError('Unexpected guide location: ' + name)
        actual = docs.sha(path)
        if actual == entry['prepared_sha256']:
            continue
        if actual != entry['before_sha256']:
            raise ValueError('Guide changed outside the reviewed patch: ' + name)
        pending.append(name)
    return pending


def apply_remaining(root, names):
    if names:
        includes = ['--include=' + name for name in names]
        git(root, 'apply', '--check', *includes, str(PATCH))
        git(root, 'apply', *includes, str(PATCH))


def verify_guides(root, entries):
    if remaining(root, entries):
        raise ValueError('Prepared guide hashes do not match')
    links, blocks = 0, 0
    for name in entries:
        text = (root / name).read_text()
        if any(marker in text for marker in ('__PENDING_', '〔待填：', 'TEST FIXTURE', 'YYYY-MM-DD')):
            raise ValueError('Unresolved publication marker in ' + name)
        for dest in set(re.findall(r'(?<!!)\[[^\]\n]*\]\(([^)\s]+)\)', text)):
            if dest.startswith(('https://', 'http://', '#')):
                continue
            target = (ROOT / name).parent / dest.split('#', 1)[0]
            if not target.exists():
                raise ValueError('Missing guide link: ' + str(target))
            links += 1
        for block in re.findall(r'```bash\n(.*?)\n```', text, re.S):
            subprocess.run(['bash', '-n'], input=block.encode(), check=True)
            blocks += 1
    main = (root / docs.MAIN).read_text()
    demo, = [block for block in re.findall(r'```bash\n(.*?)\n```', main, re.S)
             if '--l2-field --show-bev --no-field-window' in block]
    argv = shlex.split(demo.replace('\\\n', ' '))
    flags = argv[argv.index('experiments/risk_field_decision/run_cell.py') + 1:]
    options = [
        ('', cli.HERE / 'variants/progressive_l2', True),
        ('--policy-dir experiments/risk_field_decision', cli.HERE, True),
        ('--legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy',
         cli.HERE / 'baselines/l2_legacy', False),
        ('--policy-dir results/progressive_l2_20261117/policies/p22', HERE / 'policies/p22', True),
    ]
    for extra, expected, field in options:
        if extra and ('`' + extra + '`') not in main:
            raise ValueError('Guide is missing the explicit CLI option: ' + extra)
        actual = cli.parse(flags + shlex.split(extra))
        if (actual.case, actual.condition, actual.port, actual.show_bev, actual.no_field_window,
                actual.field_planner, actual.policy_dir.resolve()) != (
                'GHO_Q09', 'C1', 41000, True, True, field, expected.resolve()):
            raise ValueError('Guide command resolves differently: ' + extra)
    return dict(bash_blocks=blocks, local_links=links, parsed_policy_modes=len(options),
                documented_default='GHO_Q09/C1', port=41000, show_bev=True, no_field_window=True)


def publish():
    evidence = docs.final_values(argparse.Namespace(revision='p22', final=True,
        report_json=HERE / 'report_p22.json', report_md=HERE / 'report_p22.md', release_receipt=RECEIPT))
    meta = read(MANIFEST)
    entries = meta['documents']
    if (meta['status'] != 'FINAL_PATCH_PREPARED_NOT_APPLIED' or meta['revision'] != 'p22'
            or meta['evidence_variables'] != evidence or meta['patch_sha256'] != docs.sha(PATCH)
            or meta['source_script_sha256'] != docs.sha(Path(docs.__file__))
            or {n: v['before_sha256'] for n, v in entries.items()} != docs.EXPECTED):
        raise ValueError('Final guide patch does not match actual accepted evidence')
    paths = git(ROOT, 'apply', '--numstat', '-z', str(PATCH)).decode().split('\0')
    changed = [row.split('\t', 2)[2] for row in paths if row]
    if sorted(changed) != sorted(docs.EXPECTED):
        raise ValueError('Patch target set differs from the six reviewed guides')
    pending = remaining(ROOT, entries)
    if pending:
        with tempfile.TemporaryDirectory(prefix='p22-guides-') as tmp:
            candidate = Path(tmp).resolve()
            git(candidate, 'init', '-q')
            for name in entries:
                (candidate / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, candidate / name)
            apply_remaining(candidate, pending)
            checks = verify_guides(candidate, entries)
            if checks['bash_blocks'] != meta['bash_blocks_syntax_checked']:
                raise ValueError('Prepared shell command count differs from reviewed manifest')
            if remaining(ROOT, entries) != pending:
                raise ValueError('Guide changed during preflight')
            apply_remaining(ROOT, pending)
    checks = verify_guides(ROOT, entries)
    if checks['bash_blocks'] != meta['bash_blocks_syntax_checked']:
        raise ValueError('Shell command count differs from reviewed manifest')
    bound = [PATCH, MANIFEST, RECEIPT, HERE / 'report_p22.json', HERE / 'report_p22.md',
             HERE / 'p22_vs_p12.json', cli.HERE / 'run_cell.py', Path(docs.__file__)]
    result = dict(status='PASSED', revision='p22', checks=checks,
                  documents={name: docs.sha(ROOT / name) for name in entries},
                  sources={p.relative_to(ROOT).as_posix(): docs.sha(p) for p in bound})
    if VERIFICATION.exists():
        previous = read(VERIFICATION)
        if any(previous.get(key) != value for key, value in result.items()):
            raise ValueError('Preserve previous guide verification with differing evidence')
    else:
        result['verified_at'] = datetime.now(timezone.utc).isoformat()
        save(VERIFICATION, result)
    print('P22 guides verified:', VERIFICATION, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true', help='Wait for the existing default smoke service')
    args = parser.parse_args()
    # Documented example flags are relative to the runtime working directory.
    import os
    os.chdir(ROOT)
    if args.wait:
        while subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                              'v2xverse-p22-default.service']).returncode == 0:
            time.sleep(15)
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish()


if __name__ == '__main__':
    main()
