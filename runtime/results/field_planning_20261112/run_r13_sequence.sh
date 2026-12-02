#!/usr/bin/env bash
set -eo pipefail
cd /home/wangzhaoqing/V2Xverse/runtime
source /home/wangzhaoqing/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
while [ -e /proc/2156723 ]; do sleep 5; done
python -u experiments/risk_field_decision/field_campaign.py \
  --root results/field_planning_20261112 --revision r13 --split development \
  --cases GHO_Q09 R3A_F01 RTV_Q08 CUT_Q01 IVI_Q01 ULT_Q01 \
  >results/field_planning_20261112/r13_development.log 2>&1
python experiments/risk_field_decision/field_analysis.py \
  --root results/field_planning_20261112 --revision r13
python experiments/risk_field_decision/field_report.py \
  --root results/field_planning_20261112 --revision r13 --split development --require-pass
python -u experiments/risk_field_decision/field_campaign.py \
  --root results/field_planning_20261112 --revision r13 --split validation \
  >results/field_planning_20261112/r13_validation.log 2>&1
python experiments/risk_field_decision/field_analysis.py \
  --root results/field_planning_20261112 --revision r13
python experiments/risk_field_decision/field_report.py \
  --root results/field_planning_20261112 --revision r13 --split all --require-pass
python experiments/risk_field_decision/field_plot.py \
  results/field_planning_20261112/report_r13_all.json \
  --out results/field_planning_20261112/comparison_r13
