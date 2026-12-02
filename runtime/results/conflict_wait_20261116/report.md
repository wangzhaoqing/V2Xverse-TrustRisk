# TrustRisk 冲突区等待优化：定向回归结果

预定的1个开发条件和6个回归条件全部完成，各条件回执检查全部通过。

本报告为6个已见实例、7个条件的定向开发与回归，包含1个开发条件和6个回归条件；不是独立的新验证，不能替代此前r19的46条件评测。对照为已验收r19，候选为r20a。改善仅据仿真通行时间与停车时间判定；未统一测量路径长度、曲率、横向加速度或jerk，不声称轨迹更短或更平滑。目标场景墙钟耗时增加，不能声称实际运行提速。

| 全部预定条件 | 旧r19 | r20a |
| --- | ---: | ---: |
| 安全完成规定任务 | 7/7 | 7/7 |
| 其中安全完整通行 | 6 | 6 |
| 其中规定安全等待 | 1 | 1 |
| 碰撞次数 | 0 | 0 |
| 实际车身越界帧 | 0 | 0 |

以下效率指标仅比较双方均安全完整通行的6个配对，规定等待不计作通行失败，也不混入通行耗时。

| 双方安全完整通行配对 | 旧r19 | r20a | 变化 |
| --- | ---: | ---: | ---: |
| 累计仿真通行时间/s | 250.30 | 242.95 | -2.94% |
| 累计静止时间/s | 51.35 | 41.95 | -18.31% |
| 配对中最长一次停车/s | 4.00 | 4.00 | +0.00% |

## 目标场景 GHO_Q09/C1

| 指标 | 旧r19 | r20a |
| --- | ---: | ---: |
| 累计静止时间/s | 10.65 | 7.25 |
| 最长一次停车/s | 3.80 | 1.40 |
| 仿真全程通行时间/s | 43.75 | 43.30 |
| 实际墙钟耗时/s | 355.41 | 416.85 |

目标场景累计静止10.65→7.25个仿真秒，最长停车3.80→1.40秒；实际墙钟耗时355.41→416.85秒，增加约17.29%。
因此本次改善是仿真中的等待和启停表现，不能声称程序运行提速。单次墙钟比较也不能单独归因为算法计算开销。

## 逐条件对照

| 分组 | 场景/条件 | 旧r19结果 | r20a结果 | 仿真时间/s 旧→新 | 累计静止/s 旧→新 | 最长停车/s 旧→新 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 开发 | GHO_Q09/C1 | 安全完整通行 | 安全完整通行 | 43.75→43.30 | 10.65→7.25 | 3.80→1.40 |
| 回归 | GHO_Q09/C0 | 安全完整通行 | 安全完整通行 | 49.95→46.00 | 13.50→10.75 | 1.35→1.35 |
| 回归 | GHO_Q08/C1 | 安全完整通行 | 安全完整通行 | 42.80→39.85 | 9.40→6.15 | 2.50→1.35 |
| 回归 | RTV_Q08/C0 | 安全完整通行 | 安全完整通行 | 32.60→32.60 | 7.75→7.75 | 4.00→4.00 |
| 回归 | R3A_F01/C0 | 安全完整通行 | 安全完整通行 | 52.65→52.65 | 8.70→8.70 | 1.35→1.35 |
| 回归 | R2A_F01/C1 | 规定安全等待 | 规定安全等待 | 42.30→42.30 | 29.25→29.25 | 6.00→6.00 |
| 回归 | CUT_Q01/C1 | 安全完整通行 | 安全完整通行 | 28.55→28.55 | 1.35→1.35 | 1.35→1.35 |

规定等待行的仿真时间是固定任务的观测终点时间，不能解释为完整通行时间。逐条件退化也保留在表中。

## 证据

report.json保存计划、各comparison.json、旧基线measurement与新候选measurement的SHA-256和绝对路径。每个comparison摘要已与其measurement逐字段核对，基线哈希与原始回执一致。

- [GHO_Q09/C1 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/GHO_Q09/C1/comparison.json) · SHA-256 `f16a39131c52c83f7f606779634f129d01253d19054a876c265c0ec4f822d8ed`
- [GHO_Q09/C0 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/GHO_Q09/C0/comparison.json) · SHA-256 `b8c563f5efe15b41ddc5063d8239c396127a2b82a7f659c3848dc7a93c8b1c16`
- [GHO_Q08/C1 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/GHO_Q08/C1/comparison.json) · SHA-256 `33d356ff2eb2b11fb85d8f5f0e5ef5187b1d620f845b1bc6738c948369024f02`
- [RTV_Q08/C0 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/RTV_Q08/C0/comparison.json) · SHA-256 `c320696e7d1ed5bd6d4964bdcb02569b500ea148d661e75030d1a48ac0ed5e93`
- [R3A_F01/C0 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/R3A_F01/C0/comparison.json) · SHA-256 `5ea22b5f015b110800fe7e0f01dd3d3241b51c01f911d611fb3a95435da34de7`
- [R2A_F01/C1 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/R2A_F01/C1/comparison.json) · SHA-256 `f47a0055bf74bf54252cce1e35910c7a5a9f423a9f52aac80b29eb0bef448192`
- [CUT_Q01/C1 comparison.json](/home/wangzhaoqing/V2Xverse/runtime/results/conflict_wait_20261116/trials/r20a/CUT_Q01/C1/comparison.json) · SHA-256 `9e51b4cc3a07bf7f8dd29da0e41b1cf23ddd9079c75c62404c53da5c4a7eaeac`
