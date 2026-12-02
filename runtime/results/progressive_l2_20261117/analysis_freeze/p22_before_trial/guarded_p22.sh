#!/usr/bin/env bash
# A unique transient user unit survives the desktop client and owns all drivers.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
py=/home/wangzhaoqing/miniconda3/envs/v2xverse/bin/python
exec /usr/bin/systemd-run --user --collect --unit=v2xverse-p22 \
    -p Type=exec -p MemoryHigh=7G -p MemoryMax=8G -p MemorySwapMax=0 \
    -p OOMScoreAdjust=700 -p OOMPolicy=continue \
    --setenv=DISPLAY=:1 --working-directory="$root" \
    "$py" -u "$root/launch_revision.py" p22
