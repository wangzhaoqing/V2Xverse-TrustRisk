"""Validate the display-only BEV cells declared before the native campaign."""
import argparse
import json
from pathlib import Path

from .audit_capture import audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--revision', required=True)
    args = p.parse_args()
    plan_path = args.root/'evaluation_plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    results = {}
    for case in plan.get('bev_cases', []):
        cell = args.root/case/'C0'/args.revision
        result = audit(cell, cell/'bev_capture', case in plan.get('bev_turn_cases', []))
        if case in plan.get('bev_selected_field_cases', []):
            result['checks']['actual_field_plan_captured'] = result['selected_field_captures'] > 0
        (cell/'bev_capture/alignment_audit.json').write_text(json.dumps(result, indent=2))
        results[case] = result
    (args.root/('bev_audit_'+args.revision+'.json')).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    if not all(all(r['checks'].values()) for r in results.values()):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
