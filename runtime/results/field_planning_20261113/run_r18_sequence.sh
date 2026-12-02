#!/usr/bin/env bash
set -eo pipefail
cd /home/wangzhaoqing/V2Xverse/runtime
source /home/wangzhaoqing/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python -u experiments/risk_field_decision/field_campaign.py --root results/field_planning_20261113 \
  --revision r18 --cases R3A_F01 --conditions C0
python -u experiments/risk_field_decision/field_campaign.py --root results/field_planning_20261113 \
  --revision r18 --cases R3A_F02 --conditions C1
bash experiments/risk_field_decision/run_field_campaign.sh 20261113 41000 r18
