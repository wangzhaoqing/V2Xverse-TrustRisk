#!/usr/bin/env bash
# A unique transient user unit survives the desktop client and owns all drivers.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
py=/home/wangzhaoqing/miniconda3/envs/v2xverse/bin/python
if [[ $# == 0 ]]; then
    entry=("$root/launch_revision.py" p22)
elif [[ $# == 1 && $1 == --resume-r3 ]]; then
    entry=("$root/resume_p22.py")
else
    echo 'Usage: guarded_p22.sh [--resume-r3]' >&2
    exit 2
fi
exec /usr/bin/systemd-run --user --collect --unit=v2xverse-p22 \
    -p Type=exec -p MemoryHigh=10G -p MemoryMax=11G -p MemorySwapMax=0 \
    -p OOMScoreAdjust=700 -p OOMPolicy=continue \
    --setenv=DISPLAY=:1 --working-directory="$root" \
    "$py" -u "${entry[@]}"
