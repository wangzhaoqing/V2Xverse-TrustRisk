"""Enumerate every locally registered scenario, including unconfigured classes."""

import ast
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCENARIOS = ROOT/'simulation/scenario_runner/srunner/scenarios'


def main():
    presets = yaml.safe_load((ROOT/'simulation/leaderboard/leaderboard/scenarios/scenario_parameter_3.yaml').read_text())
    rows = []
    imports = {alias.name: node.module.split('.')[-1] for node in ast.parse((SCENARIOS/'__init__.py').read_text()).body
               if isinstance(node,ast.ImportFrom) for alias in node.names}
    for path in sorted(SCENARIOS.glob('*.py')):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef) or not any(
                isinstance(decorator, ast.Attribute) and decorator.attr=='register'
                for decorator in node.decorator_list
            ):
                continue
            if imports.get(node.name) != path.stem:
                continue
            configured = [group for group,choices in presets.items()
                          if group.startswith('Scenario') and node.name in choices]
            parameters = sorted({entry.slice.value.s for entry in ast.walk(node)
                if isinstance(entry,ast.Subscript) and isinstance(entry.value,ast.Name)
                and entry.value.id=='scenario_parameter' and isinstance(entry.slice,ast.Index)
                and isinstance(entry.slice.value,ast.Str)})
            rows.append(dict(scenario_class=node.name, source=str(path.relative_to(ROOT)),
                configured_slots=configured, required_parameters=parameters,
                role='control' if node.name=='FreeRide' else 'robustness' if node.name=='ControlLoss' else 'interaction',
                status='CONFIGURATION_PENDING' if not configured else 'ROUTE_SCREENING',
                native_activated=False,verified_hard_interaction=False))
    document = dict(scope='All scenario classes registered in this checkout; each class requires a native activation receipt.',
                    classes=len(rows),scenarios=rows)
    (HERE/'all_types.json').write_text(json.dumps(document,ensure_ascii=False,indent=2)+'\n')
    lines=['# 全部场景类覆盖清单','',
           '| 场景类 | 配置入口 | 当前阶段 |','|---|---|---|']
    lines.extend('| {} | {} | {} |'.format(row['scenario_class'],', '.join(row['configured_slots']) or '需接入配置',
                 '待原生触发验证') for row in rows)
    (HERE/'全部种类清单.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(document,ensure_ascii=False))


if __name__=='__main__':
    main()
