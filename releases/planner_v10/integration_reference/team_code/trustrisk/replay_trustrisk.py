from __future__ import print_function

"""Replay JSONL decision inputs without CARLA.

Each non-empty line is a ``SceneFrame`` dictionary.  This runner exercises the
public multi-frame decision boundary and can assert optional ``expected`` keys.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

try:
    from .research_contracts import SceneFrame
    from .research_runtime import TrustRiskResearchRuntime
except (ImportError, ValueError):
    from research_contracts import SceneFrame
    from research_runtime import TrustRiskResearchRuntime


def _matches(output, expected):
    actual = output.to_dict()
    failures = []
    for key in ("level", "state", "control_mode", "selected_path", "reason"):
        if key in expected and actual.get(key) != expected[key]:
            failures.append("{} expected={!r} actual={!r}".format(
                key, expected[key], actual.get(key)))
    if "reason_contains" in expected:
        token = str(expected["reason_contains"])
        if token not in actual.get("reason", ""):
            failures.append("reason missing {!r}: {!r}".format(
                token, actual.get("reason")))
    return failures


def replay(input_path, prediction_source, output_path=None):
    runtime = TrustRiskResearchRuntime(prediction_source=prediction_source)
    outputs = []
    failures = []
    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            frame = SceneFrame.from_dict(json.loads(line))
            output = runtime.step(frame)
            record = output.to_dict()
            record["timestamp"] = frame.timestamp
            outputs.append(record)
            for failure in _matches(output, frame.expected):
                failures.append("line {}: {}".format(line_number, failure))

    if output_path is not None:
        with Path(output_path).open("w", encoding="utf-8") as handle:
            for record in outputs:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    levels = Counter(item["level"] for item in outputs)
    modes = Counter(item["control_mode"] for item in outputs)
    summary = {
        "frames": len(outputs),
        "levels": dict(levels),
        "control_modes": dict(modes),
        "expectation_failures": failures,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="JSONL replay input")
    parser.add_argument("--source", default="oracle_ground_truth",
                        choices=["oracle_ground_truth", "kinematic_baseline",
                                 "vehicle", "rsu", "fused_baseline"])
    parser.add_argument("--output", default=None, help="optional decision JSONL")
    args = parser.parse_args()
    summary = replay(args.input, args.source, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    if summary["expectation_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

