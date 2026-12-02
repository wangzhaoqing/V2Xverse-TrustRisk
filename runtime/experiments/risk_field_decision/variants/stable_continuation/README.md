# 减少重复停车的可选策略 r20a

本目录是 r20a 历史冻结可选策略，通过显式 `--policy-dir experiments/risk_field_decision/variants/stable_continuation` 使用，不随当前 L2 默认切换。当前联合规划结果见[最终报告](../../../../results/progressive_l2_20261117/report_p22.md)。复现本页 r19 对照须显式 `--policy-dir experiments/risk_field_decision`；BEV 等级与实测速度属于公共显示。下方数值与七条件范围均为 r20a 历史记录。

在当前帧重新生成、检查所有候选后，如果上一延续几何的代价不超过本帧最优值 0.25，则优先检查它。这样可减少过渡长度 d3/d4.5/d6 短暂切换带来的确认重置。当前碰撞、道路、执行边界、连续确认、行人和阻挡保护仍然执行；不复用上一帧的安全结果。

在 `runtime`、已激活 v2xverse 环境且原项目 41000 实例空闲并载入 Town05 后运行：

```bash
out="$PWD/results/stable_wait_$(date +%Y%m%d_%H%M%S)"
FAST_EVAL=1 CUDA_LAUNCH_BLOCKING=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  bash scripts/with_legacy_paths.sh python -u experiments/risk_field_decision/run_cell.py \
  --l2-field --show-bev --no-field-window \
  --policy-dir experiments/risk_field_decision/variants/stable_continuation \
  --case GHO_Q09 --condition C1 --port 41000 --out "$out"
```

目标场景相对已验收 r19：累计静止 10.65→7.25 个仿真秒，最长静止 3.80→1.40 秒，通行 43.75→43.30 秒，均安全完整通行。该对照的墙钟耗时 355.41→416.85 秒，实际运行尚未提速。不能据此声称轨迹更短、更平滑或跨场景普遍更好。

预定范围是 6 个已见实例、7 个条件的定向开发与回归，不属于新的独立验证，也不替代 r19 的 46 条件矩阵。逐条件结果与证据见[本轮报告](../../../../results/conflict_wait_20261116/report.md)。
