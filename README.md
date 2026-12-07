# Current frozen planner: V10

[2026-12-07 progress: method, source, results and limitations](releases/planner_v10/README.md). V8/V9 retained as evaluation baselines.

[协同感知预测接入说明（给合作同学与 Codex）](docs/integration_v10/README.md) · [Codex 合并任务](docs/integration_v10/CODEX_TASK.md)

---

# V2Xverse × TrustRisk

车路协同感知、预测、TrustRisk 分级决策和 L2 时空风险场联合规划的研究工作区。仓库已公开；当前冻结方法为 V10，另保留原 2026-12-02 开发快照。接入新感知预测系统请优先阅读上方 V10 接入说明，历史文档不代表当前运行策略。

基于 [CollaborativePerception/V2Xverse](https://github.com/CollaborativePerception/V2Xverse) 扩展。上游项目说明、引用以及随源码提供的第三方许可保留在原目录。这是当前研究扩展快照，不是上游官方发行版。

## 入口

- [使用指南](runtime/使用指南.md)：CARLA 联调、TrustRisk 接入和常用命令。
- [风险场规划说明](runtime/experiments/risk_field_decision/风险场规划使用说明.md)：L2 规划、实时 BEV 和验证。
- [项目资料](runtime/项目资料)：任务书、论文主图、报告和含演示视频的 PPT。
- [上传范围与环境恢复](GITHUB_UPLOAD.md)：明确哪些外部依赖需要另行恢复。
- [完整文件校验清单](WORKSPACE_MANIFEST.json)：本次快照的逐文件 SHA-256。

## 目录

实际运行目录为 `runtime/`。顶层 `experiments`、`results`、`项目资料` 和 `使用指南.md` 是相对符号链接，与本地布局一致。模型与数据不会跟随符号链接从工作区外自动上传。

`results/` 仅保留共享冻结运行代码、策略、场景与汇总资料，不能整体删除。特别是 `runtime/results/trustrisk_main_completion_r4_20261028_021930/freeze/` 是现有运行入口的代码依赖。

## 环境

现有冻结运行器校验 CARLA 构建号 `784d9b9f`，随项目 Python 客户端标记为 **0.9.10 / Python 3.7**。恢复时以代码及使用指南的实际要求为准，不应直接以其他 CARLA 版本替换。

先按 [恢复说明](GITHUB_UPLOAD.md) 补齐 CARLA 服务端、模型和必要数据，再在 `runtime/` 中使用 `scripts/setup_v2xverse_env.sh` 重建 Conda 环境。已有环境可继续用 `conda activate v2xverse`。

## 结果口径

报告区分历史 32 条件、P22 七项定向回归、新的 P22/M2 32 对配对，以及 46 条件完整矩阵。零碰撞、完整通行和规定安全等待是不同指标。请阅读各结果文件的统计范围和验收状态。此快照未重新运行全部仿真，也不包含全部原始帧级证据。
