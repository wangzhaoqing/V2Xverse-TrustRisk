# 最终验收后的文档补丁草稿

这是待应用草稿。当前 P12 全部 7 条件尚未验收，默认仍为 r19；本文件不宣布成功、不修改运行入口。只有完整原生结果、逐 tick 事前执行管、控制/道路/BEV 证据及最终报告均通过，并且默认入口确实切换后，才应用下面替换。若版本继续迭代，先更新发布路径，不能把当前单例或部分通过写成完整结论。

发布时仅从实际最终报告填写以下路径变量；下面 `${...}` 是文案模板占位，应用时替换为字面路径，不把未定义变量留在用户指南中。路径均相对 `runtime`：

```text
FINAL_POLICY_DIR=results/progressive_l2_20261117/policies/<最终验收版本>
FINAL_REPORT_MD=results/progressive_l2_20261117/report.md
FINAL_REPORT_JSON=results/progressive_l2_20261117/report.json
```

命令保留显式冻结策略，开发副本可用 `experiments/risk_field_decision/variants/progressive_l2`。历史 r19 必须显式指定 canonical HERE，即 `experiments/risk_field_decision`；历史旧 L2 必须同时指定 `--legacy-field-planner` 和 `baselines/l2_legacy`。三个入口不能混用名称。

本次审查时的文件身份与行号如下；应用时先校验锚点仍唯一，行号只作定位。旧统计和原始证据均保留。

| 文件（runtime 相对路径） | SHA-256 |
|---|---|
| `使用指南.md` | `180865f7062beeb7e593ec7f83eac7d129d03e159294e357279c7605bdcbed34` |
| `experiments/risk_field_decision/风险场规划使用说明.md` | `e733e2687c64d1c222d4e98fb278c5a4672ac8a3756ffc13ab656660d37094b4` |
| `experiments/risk_field_decision/README.md` | `8aae741fb10f315356296abd25c5520a1dad473af12d5716440b3dbdba075263` |
| `experiments/risk_field_decision/variants/stable_continuation/README.md` | `c203a4921975202893cbafb90c56ea3c71ca080e827d7744071272d1a213b6e7` |

## 1. 使用指南.md

1. 第 123 行章节标题保留。第 125 行段落末尾追加：

> 以下命令显式使用最终验收的冻结联合规划策略。默认 `--l2-field` 同样启用联合规划；冻结策略身份、逐条件结果和适用范围见[本轮报告](${FINAL_REPORT_MD})。该轮是 6 个既有实例、7 个开发与回归条件，不代表重跑了历史 46 条件矩阵。

2. 第 130 行唯一行 `  --l2-field --show-bev --no-field-window \` 后增加一行：

```bash
  --policy-dir "$PWD/${FINAL_POLICY_DIR}" \
```

3. 第 139 行以 `` `--l2-field`已默认使用r19时序格点规划`` 开头的整段，替换为：

> 当前 `--l2-field` 默认启用 L2 横纵向联合规划，以连续整车接触、完整两秒执行道路范围和实际控制证据作硬检查，高斯风险势及完整空间走廊用于排序。复现 r19 时显式加入 `--policy-dir experiments/risk_field_decision`；复现旧 L2 对照需同时加入 `--legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy`。历史 r19 的 23 实例、92 格结果及五个受阻条件仍见[历史完整配对报告](results/field_planning_20261113_r19/report_r19_all.md)，历史默认命令回执见[旧验收记录](results/field_planning_20261113_r19/release/validation.json)，这些数字不作为当前七条件结果。当前效果与实际轨迹质量只引用[最终报告](${FINAL_REPORT_MD})，不据单例推断更平滑或更快。

4. 第 105 行历史 P4 段落中唯一句 `默认 P4 仍有 R3 静止车绕行受阻的问题；`，改为 `该历史 P4 策略仍有 R3 静止车绕行受阻的问题；`。历史命令、数字和证据链接不动。

第 137 行 r20a 可选策略段落与最终显示/回放段落保留；r20a 命令已经显式指定其目录。

## 2. 风险场规划使用说明.md

文件：`experiments/risk_field_decision/风险场规划使用说明.md`。

1. 第 3 行 `` `run_cell.py --l2-field` 默认启用`` 开头的整段，替换为：

> `run_cell.py --l2-field` 默认启用 L2 横纵向联合规划，正式复现时仍显式指定冻结 `--policy-dir`。选定策略中的 `l2_field/risk_planner.py` 复用 BEV 显示的同一 `OccupancyField`：热图为未来两秒占用势的空间峰值包络，规划按实际到达时刻检查整车接触并查询风险势。当前冻结版本、七条件范围及结果见[最终报告](../../${FINAL_REPORT_MD})；[联合规划说明](variants/progressive_l2/README.md)和[任务书](variants/progressive_l2/L2联合规划任务书.md)说明实现及失败迭代。

2. 第 5–14 行整个唯一 `mermaid` 块，替换为：

```mermaid
flowchart LR
  S["车端与实际交付的 RSU LiDAR"] --> P["复用融合感知、预测及全部双端假设"]
  P --> F["同一时序 OccupancyField"]
  F --> R["L2 横纵联合候选与走廊软排序"]
  R --> A["连续整车接触 + 两秒执行道路 + 执行能力硬检查"]
  A --> C["L2 几何控制 / 受检 NAV 交还"]
  C --> W["原项目 CARLA 与逐 tick 实测审计"]
  F --> B["BEV 两秒峰值图"]
  W --> B
```

3. 第 41 行唯一行 `  --l2-field --show-bev --no-field-window \` 后加入同样的冻结策略参数：

```bash
  --policy-dir "$PWD/${FINAL_POLICY_DIR}" \
```

4. 第 47 行以 `GHO_Q09 可检查路旁静止车` 开头的整段，替换为：

> GHO_Q09 可观察冲突区等待和风险场实际选轨；换 `--case RTV_Q08` 检查转弯地图、车框和轨迹对齐。R3A 场景在对照与候选中都加 `--adaptive-bypass`；其已知道路包装器、闭包母函数和 `LaneFootprintMap` 身份会严格校验，路口检查与原检查共用包装地图，原生诊断另列。C1 按仿真时钟注入 400ms 路侧交付延迟。建场和实际选轨分开统计，每次使用新输出目录。

5. 第 51–56 行 `## 规划与控制的入口` 下原 1–6 六条全部替换，避免继续把 r19 的 d3/d4.5/d6、1m/s 恢复和原控制器当作新默认：

> 1. 复用已有融合检测、跟踪预测、独立车端/路侧假设与公开导航线；保留来源和实际仿真时钟，不用其他车辆真值删减目标。
> 2. 五次 Frenet 曲线从当前位姿及实际转向对应的初始曲率开始，联合比较横移、过渡长度和速度。连续整车接触覆盖完整两秒名义/快/慢执行范围；高斯风险尾部和完整空间走廊仅用于排序，不另设低速停车门槛。
> 3. 从同一密集几何截取两秒内最大执行进度的完整弧段；前缀、名义、慢与快边界四项道路检查都要通过。完整远端几何继续记录，优先选择远端也合法的候选，没有此类候选时可用四项硬检查通过的 fallback。路口仅对同一 junction 内、`None` 无标线且公开路线支持的合法连接，以最大 0.1m 车身网格检查联合 Driving 面；实线/路缘、非路口、错向、出面等仍拒绝。这是采样检查，原生 False 保留。
> 4. L2 移动候选横向加速度工程搜索上限为 4m/s²，舒适参考为 2m/s²，不是已辨识的动力学极限。控制与规划共用 NAV 安装时真实物理缓存；快边界保留单个 0.2s 保持周期的 target+1.6m/s 超调假设。事前跟踪初始界固定为 8cm，来自保留的 P9 开发反例，不反向补发旧证书。窄测量框以四角包络构造形状，半尺寸只向上补至 0.04m，并随原预测中心整体平移，不删低置信目标、不添加历史硬尾巴。
> 5. 选轨后由 L2 几何控制器持续负责路径；无通过候选时保持最后实际转向并全刹。只有原生 L0/L1、`keep` 路径、公开路线对齐和车身余量合格，且基于真实 NAV 首舵角与原生目标速度建立的独立执行模型通过接触及道路检查，才交还 NAV。原生航点、原生指标和新执行模型分别保存。
> 6. BEV 与同步仿真主循环按同帧状态刷新，显示最终等级、实测速度及实际交给控制器的轨迹；显示端不 tick。每场核对实际碰撞、车身道路占用、控制链及逐 tick 事前执行管。风险场是相对占用势，不是已标定碰撞概率；实际端到端耗时另计。

6. 第 58 行以 `实现方法和文献取舍见` 开头的整段，替换为：

> 原始方法与文献取舍见[历史任务书](风险场规划任务书.md)，当前实现见[联合规划任务书](variants/progressive_l2/L2联合规划任务书.md)。`--field-planner` 保留为 `--l2-field` 的兼容标志。复现 r19 时使用 `--l2-field --policy-dir experiments/risk_field_decision`；复现更早的旧 L2 时使用 `--l2-field --legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy`。`--legacy-field-planner` 不能单独代替策略目录选择，也不能和 progressive 策略清单混用。未启用 `--l2-field` 的原有入口保持各自策略。

7. 第 60 行 r20a 整段只把 `默认策略继续使用r19` 改为 `r20a作为历史可选策略保留，当前默认联合规划的结果另见[最终报告](../../${FINAL_REPORT_MD})`；其历史数据和链接不变。

8. 第 64 行 `先运行约一秒的单元、场景协议和证据回归：` 改为 `先运行单元、场景协议和证据回归：`。

9. 在第 70 行历史批测命令块之前插入：

> 以下 `run_field_campaign.sh` 是历史 r19 与旧 L2 的 23 实例、C0/C1、双方共 92 格复现；它通过 `field_campaign.py` 显式冻结 canonical `experiments/risk_field_decision` 和 `baselines/l2_legacy`，不会随单场默认入口切换为联合规划。`field_v1` 是历史批次标签，不是当前 progressive 版本。当前七条件定向试验使用独立的 `progressive_l2_20261117` 计划、冻结策略和逐格证据，见[最终报告](../../${FINAL_REPORT_MD})及[声明](../../results/progressive_l2_20261117/plan.json)，不能把两组结果混合统计。

第 71–78 行历史命令和 92 格语义保留。第 76 行的 `随附分组是本轮冻结验证清单` 改为 `随附分组是该历史批次的冻结验证清单`。

10. 第 80–82 行历史输出字段段落后追加：

> 当前联合规划的报告为[Markdown](../../${FINAL_REPORT_MD})与[JSON](../../${FINAL_REPORT_JSON})，策略位于 `${FINAL_POLICY_DIR}`，每格证据位于 `results/progressive_l2_20261117/trials/<版本>/<场景>/<条件>/`。其独立审计还核对连续接触、四项执行道路、原生诊断保真、包装器身份以及逐 tick 事前执行管；实际轨迹质量从 50ms 自车状态只读提取，完整路线与规定安全等待分别统计，不输出未经验证的 jerk。

11. 第 88 行 `## 本轮验收结果` 改为 `## 历史 r19 验收结果`。第 90–105 行历史表格与数字全部保留。在该标题前增加：

> 当前联合规划的七条件结果、局限与退步逐项见[最终报告](../../${FINAL_REPORT_MD})；此处不复制未完成的数字，不将旧 46 条件表当作当前覆盖。

12. 第 107 行以 `默认入口另在GHO_Q09/C0实跑通过` 开头的整段，替换为：

> 历史 r19 默认入口曾在 GHO_Q09/C0 额外安全通行，49.95 个仿真秒、58 次实际选轨，真实 X11 的 999 帧与控制帧核对通过，见[历史回执](../../results/field_planning_20261113_r19/release/validation.json)。该记录既不计入 r19 主表，也不是当前新默认命令的验收；现在复现该策略须显式 `--policy-dir experiments/risk_field_decision`。

## 3. risk_field_decision/README.md

文件：`experiments/risk_field_decision/README.md`。

1. 第 3–5 行两个首段整体替换为：

> BEV 显示实际生效的 TrustRisk 等级和同帧实测速度。`run_cell.py --l2-field` 默认启用 L2 横纵向联合规划，正式复现请显式指定冻结策略：`--policy-dir ${FINAL_POLICY_DIR}`。当前版本、六实例七条件范围、逐条件结果及实际轨迹质量见[最终报告](../../${FINAL_REPORT_MD})；实现和运行见[联合规划说明](variants/progressive_l2/README.md)与[风险场规划使用说明](风险场规划使用说明.md)。该定向试验不替代历史 46 条件矩阵。
>
> 历史 r19 通过 23 实例、双方 92 格配对验收的结果及五个受阻条件仍见[原报告](../../results/field_planning_20261113_r19/report_r19_all.md)，复现时显式 `--policy-dir experiments/risk_field_decision`。减少重复停车的 r20a 保留为[可选策略](variants/stable_continuation/README.md)。更早的旧 L2 需同时使用 `--legacy-field-planner --policy-dir experiments/risk_field_decision/baselines/l2_legacy`；仅切开关不能替代目录选择。下面 P4 与前期可视化为历史记录。

2. 第 13 行唯一句 `默认运行继续使用根目录的 P4` 改为 `当时的非L2研发入口使用根目录的 P4`。在第 17 行历史 `## 怎样运行` 前加一句 `以下命令复现历史 P4；当前联合规划单场命令见上方集中使用说明。`。

3. 历史 P4 命令第 38–39 行显式绑定原策略目录，保持无 `--l2-field`：

```bash
bash scripts/with_legacy_paths.sh python "$exp/run_cell.py" --case GHO_Q03 \
  --policy-dir "$PWD/experiments/risk_field_decision" \
  --condition C0 --port 41000 --out "$out"
```

4. 第 63 行以 `启用 run_cell.py --l2-field` 开头的整段，替换为：

> 当前 L2 联合规划、历史 r19/旧 L2 的目录选择和原项目 CARLA 运行，统一见[风险场规划使用说明](风险场规划使用说明.md)。网页诊断可另加 `--view-port 0`；历史双栏窗口及 CARLA 回放见 [L2 显示与回放记录](l2_field/README.md)，其旧参数和旧结果不代表当前验收。

5. 第 76 行 BEV 示例的唯一行 ``  --l2-field --no-field-window --show-bev --case RTV_Q08 --condition C0 --port 41000 \`` 后加入：

```bash
  --policy-dir "$PWD/${FINAL_POLICY_DIR}" \
```

历史研究、表格、图片和文献保留。

## 4. stable_continuation/README.md

文件：`experiments/risk_field_decision/variants/stable_continuation/README.md`。

第 3 行第一段整体替换为：

> 本目录是 r20a 的历史冻结可选策略，通过显式 `--policy-dir experiments/risk_field_decision/variants/stable_continuation` 使用，不随当前 L2 默认入口切换。当前默认联合规划及逐条件验收见[最终报告](../../../../${FINAL_REPORT_MD})。复现本页的 r19 对照须显式使用 `--policy-dir experiments/risk_field_decision`；BEV 的等级与实测车速是公共显示功能，各策略均可显示。

其余算法描述、已显式指定目录的命令和历史数值不变；不把 r20a 历史七条件与新联合规划七条件合并。

## 应用后的有限核对

只做与发布有关的核对：模板变量已全部替换、四文档链接有效、命令 `bash -n` 通过，`run_cell.py` 默认仅对 `--l2-field` 切换；显式 canonical HERE 的 r19 和 `--legacy-field-planner` 加旧 baseline 仍可选。运行已批准的默认命令验收时另用空闲 41000 世界与新输出目录，不能把旧 r19 默认回执改名充当新默认回执。

本草稿未改任何主文档、源码、identity、历史证据或默认配置，也未启动/连接 CARLA。
