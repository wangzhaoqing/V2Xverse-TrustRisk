#!/usr/bin/env bash
set -euo pipefail
working="$(cd "$(dirname "$0")" && pwd)"
runner=/home/wangzhaoqing/miniconda3/envs/v2xverse/bin/python
bundled=/home/wangzhaoqing/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
while ! "$runner" -c '
import json,sys
try:
    state=json.load(open(sys.argv[1]))
except (OSError,ValueError):
    sys.exit(1)
sys.exit(0 if state["stage"] == "PAIRED_COMPLETE" else 1)
' "$working/state.json"; do
  if ! systemctl --user is-active --quiet v2xverse-p22-m2-20261126.service; then
    echo 'Paired queue ended before verified completion' >&2
    exit 4
  fi
  sleep 45
done
"$bundled" "$working/publish_paired_ppt.py"
exec "$runner" -u "$working/run_matrix.py" --phase recovery
