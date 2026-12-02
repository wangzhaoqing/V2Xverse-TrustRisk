"""Exercise the real CLI parser without connecting to a simulator.

Extract only the argument-parsing statements from run_cell.main so the
heavy model/evaluator imports and world mutations cannot run. Native default
command validation remains a separate, mandatory CARLA smoke trial.
"""
import argparse
import ast
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[2]/'experiments/risk_field_decision'


def parse(arguments):
    source = HERE/'run_cell.py'
    tree = ast.parse(source.read_text())
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == 'main')
    selected = []
    active = False
    for node in main.body:
        names = [target.id for target in getattr(node, 'targets', [])
                 if isinstance(target, ast.Name)]
        if 'p' in names:
            active = True
        if 'd' in names:
            break
        if active:
            selected.append(node)
    assert selected, 'Actual parser block not found'
    namespace = dict(argparse=argparse, Path=Path, HERE=HERE,
                     read=lambda path: json.loads(path.read_text()))
    before = sys.argv
    try:
        sys.argv = [str(source)]+arguments
        with redirect_stderr(io.StringIO()):
            exec(compile(ast.Module(body=selected), str(source), 'exec'), namespace)
    finally:
        sys.argv = before
    return namespace['a']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-default', choices=['r19', 'progressive'], required=True)
    args = parser.parse_args()
    progressive = HERE/'variants/progressive_l2'
    default = progressive if args.expected_default == 'progressive' else HERE
    cases = [([], HERE), (['--optimize'], HERE),
             (['--l2-field'], default),
             (['--l2-field', '--field-planner', '--show-bev'], default),
             (['--l2-field', '--legacy-field-planner'], HERE),
             (['--l2-field', '--policy-dir', str(HERE)], HERE),
             (['--l2-field', '--policy-dir', str(progressive)], progressive)]
    checks = []
    for flags, expected in cases:
        value = parse(flags+['--out', '/tmp/argument-parser-only-no-run'])
        assert value.policy_dir.resolve() == expected.resolve(), (flags, value.policy_dir)
        assert value.field_planner == ('--l2-field' in flags and
                                       '--legacy-field-planner' not in flags)
        checks.append(dict(arguments=flags, policy_dir=str(value.policy_dir.resolve())))
    invalid = [['--field-planner'], ['--legacy-field-planner'],
               ['--l2-field', '--legacy-field-planner', '--policy-dir', str(progressive)]]
    for flags in invalid:
        try:
            parse(flags+['--out', '/tmp/argument-parser-only-no-run'])
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError('Invalid CLI unexpectedly accepted: '+repr(flags))
    print(json.dumps(dict(status='PASS', expected_default=args.expected_default,
                          valid=checks, rejected_arguments=invalid), indent=2))


if __name__ == '__main__':
    main()
