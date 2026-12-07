# TrustRisk、风险场与 V10 规划控制接入说明

日期：2026-12-07。交付对象：负责 V2X 协同感知预测的同学，以及在其代码空间中完成集成的 Codex。

本次合并目标是：**使用你方真实协同感知与预测输出，驱动我方 TrustRisk 判级、风险场、V10 路径规划和控制，形成闭环。** 你方保留感知模型、预测模型、训练代码、模型权重及传感器流程；我方提供冻结的决策规划实现。先完成输入适配与行为复现，再讨论联合优化。不要在首次合并中同时更换两边模型和决策参数。

建议把本文件、[给 Codex 的执行任务](CODEX_TASK.md)和仓库地址一起提供给对方。本文中的文件路径均相对于本研究仓库根目录；**不要照抄原机器的绝对路径**。

## 1. 交付版本与使用边界

仓库：<https://github.com/wangzhaoqing/V2Xverse-TrustRisk>

- 冻结算法标签：`planner-v10-frozen-20261207`。
- 冻结算法提交：`27e8f21ce739fbbba45f91e19e6e36757561cb2f`。
- 冻结模块：[`releases/planner_v10/policy/`](../../releases/planner_v10/policy/)，78 个 Python 文件，哈希见 [`FREEZE.json`](../../releases/planner_v10/FREEZE.json)。
- 本接入文档和补充源码参考是冻结后的交付材料，位于 `main`；**旧算法标签下没有这份新增文档**。获取 `main` 的交付材料，再按冻结清单验证算法。
- 已装配源码参考：[`integration_reference/`](../../releases/planner_v10/integration_reference/)。它来自 V10 实际运行目录，解决只拿增量策略文件、缺少基础模块的问题；不是新算法版本，也不是已经完成的独立 SDK。

V10 在现有 21 条件开发集上记录到 18 项零碰撞到达、1 项碰撞条件、2 项受阻。强制切入和违法路口侵入仍有受阻，无信号路口存在骑行者碰撞。到达判定包含原有终点容差，不能等同于全部交通规则或交互闭环通过。这些结果属于原感知、预测、车辆、路线和仿真环境；换成你方预测后必须重新测试，不能继承这个成功率。原始摘要见 [V10 发布说明](../../releases/planner_v10/README.md)。

本次优先保留的语义：

1. 仅保留实际输出等级 **L0、L2、L3**；L1 不作为运行状态。
2. 有风险场的方法中，**L0 仍使用名义 MPPI，但不构建、不查询风险场代价**；进入 L2 或交互保持状态后才使用风险场规划。不能因为 L0 用 MPPI，就把风险场常开。
3. L2 进入后保留交互记忆；从感知和公开路线判断交互解除，再连续安全 3 秒才交还 L0。不能使用场景名称、成功标记或演员脚本状态判断解除。
4. 无解停车不自动等于紧急危险。保留实际紧急 L3 和制动；不要只修改界面等级，也不要删掉真正的碰撞约束。
5. 统一算法、统一参数，不按场景编号选动作、阈值或终点。基线方法保留自己的原实现，不受本次接入影响。

## 2. 双方模块边界

```mermaid
flowchart TD
    A[你方 车端与路侧感知 跟踪 多模态预测] --> B[新增适配层 坐标 时间 身份 尺寸 不确定性]
    E[自车状态 车辆参数 公开地图与任务路线] --> B
    B --> C[TrustRisk 当前轨迹风险与 L0 L2 L3 状态]
    B --> F[L2 同帧时序风险场与点云低障碍补层]
    C --> P[V10规划 L0名义MPPI L2空间引导与控制一致MPPI]
    F --> P
    P --> D[最终轨迹 实际首控制与等级]
    D --> V[你方 CARLA Agent 执行一次控制]
    V --> E
    V --> Q[独立评测与同步录像]
```

|内容|负责方|本次接入要求|
|---|---|---|
|车路数据采集、协同检测、跟踪、未来轨迹预测|你方|保留原模型；输出真实检测与预测结果、来源及时间|
|坐标、时钟、目标身份和预测格式适配|集成代码|实现显式适配层；不要让 planner 猜单位和坐标|
|风险等级、交互保持/解除|我方冻结逻辑|接入真实管理器状态；不能只改 HUD|
|时序风险场、实际感知低障碍补层|我方逻辑与输入适配|必须真正接到你方数据，避免仍调用旧检测器|
|V10 空间引导、MPPI、首控制及执行模型|我方冻结逻辑|先保持车辆模型和控制语义，再做独立优化|
|地图、全局任务路线、车辆自运动|你方平台|提供公开路线与自车状态；保留真实任务终点|
|场景脚本、终止条件、真值评测、CARLA 录像|评测平台|与决策路径分离；不要导入作为在线输入|

## 3. 应读取和迁移哪些代码

### 3.1 先读这些文件

下表中的 `R` 指 `releases/planner_v10/integration_reference`，`P` 指 `releases/planner_v10/policy`。

|入口|作用与注意事项|
|---|---|
|`R/team_code/trustrisk/types.py`|现有 `TrajectoryPrediction` 定义；现有字段是单模态 `[T,2]`|
|`R/team_code/trustrisk/multilevel_decision.py`|`MultiLevelDecisionManager.step`、轨迹风险评估、基本判级和最终结果|
|`R/adapter/level_persistence.py`|当前实际使用的三等级封装、L2 交互保持及 3 秒交还；不要换成 `P/parent/level_persistence.py` 旧版|
|`R/adapter/interaction_episode.py`|由观测及路线维护交互生命周期|
|`R/adapter/l2_field/online.py`、`risk_planner.py`|`Session` / `RiskSession` 装配及同帧数据、结果的衔接|
|`R/adapter/l2_field/fast_round.py`|实际安装的 `joint_plan`；决定 L0 零风险接口和 L2 风险场调用|
|`R/adapter/l2_field/field.py`|`OccupancyField` 与 `assemble`；把预测和观测组装成风险场|
|`R/adapter/live_policy.py`、`risk_field.py`|旧双源感知流和 `Upload` / `RiskCloud`；接入你方数据时不能继续静默跑旧检测器|
|`P/observed_only.py`、`prediction_support.py`、`corroborated_motion.py`|真实观测与预测的处理、来源协同及额外假设处理|
|`P/planner_backend.py`、`mppi_native.py`|后端选择；L0 名义 MPPI，风险激活分支转入 `control_coherent.search`|
|`P/control_coherent.py`、`path_guide.py`、`spatial_search.py`、`road_window.py`|V10 风险激活时的控制一致规划、SE(2) 空间引导和道路代价|
|`P/nominal_contact.py`、`prepared_commands.py`|实际指令首段与名义车身接触检查、控制指令绑定|
|`R/adapter/navigation_control.py`|最终使用所选候选的 `prepared_control`，避免被另一套 PID 覆盖|
|`R/team_code/pnp_infer_action_e2e.py`|旧系统中预测生成 → `manager.step` → controller → `VehicleControl` 的真实插入位置|
|`R/adapter/paired_agent.py`|安装顺序参考；含旧平台和评测依赖，不要整体覆盖你方 Agent|

`R` 中保存了 164 个源码文件及 [MANIFEST](../../releases/planner_v10/integration_reference/MANIFEST.json)，按原字节保留；其中部分文件是旧装配、显示或评测辅助，不是本次都要启用的算法。7 个关键装配/决策文件在 V10 的 21 个运行目录中逐字节相同，记录在清单中。这项核对不替代接入后全栈数据流验证。

### 3.2 两个不要误用的入口

- `runtime/simulation/leaderboard/team_code/june_bridge/runtime.py` 的 `JuneResearchBridge` 是 **record-only / shadow-only**。打开它只能采集对照数据；`motionnet_passthrough` 会保留旧控制。不能把“日志里出现新预测”当作接入了新决策，也不要仅把 `JUNE_SHADOW_ONLY` 改成 0：原实现明确不支持。
- `trustrisk/research_runtime.py` 是旧决策核心的研究包装器，默认来源涉及 oracle。它没有自动装入 V10 风险场、MPPI 和当前交互保持逻辑。`ActorPrediction` 的多模态字段也不代表 V10 已对全部模式做规划。

### 3.3 推荐迁移方式

在你方仓库新建 `codex/integrate-trustrisk-v10` 分支，将我方内容放入独立命名空间，如 `third_party/trustrisk_v10/`，在外层新增 `integration/trustrisk_adapter/`。这是目标目录建议，不是已有可直接 import 的包。

不要整仓覆盖、不要合并旧 `results/`、不要直接运行包含本机路径的 `stage_candidate.py`。可借助 `R` 中已装配的结果提取生产调用链，避免重新执行历史字符串替换补丁。迁移时调整包导入和环境路径，逐项记录变更；原冻结 `policy/` 及其哈希保留作为对照。

`risk_planner.py` 尾部通过 `fast_round.install(RiskSession)` 覆盖方法，`planner_backend.configure` 再安装 MPPI 候选生成；因此不能只看类定义中较早的旧 `joint_plan` 就断定运行算法。**对方 Codex 必须同时检查文件尾部、动态绑定、配置和最终实际调用的方法。**

## 4. 感知预测输入契约

现有代码的接口分散在管理器、tracker、双源流和风险场中；没有现成的 `V10Planner.step(json)` 公共 API。建议实现一个统一 `PredictionFrame` 适配层，把下面的协议映射到这些实际入口。[示例 JSON](prediction_frame.example.json)是**建议的交接格式**，不是现有程序已能直接读取的格式。

### 4.1 每帧共同信息

|字段|含义|
|---|---|
|`frame_id`、`decision_time_s`|同一仿真帧和仿真时间；不使用系统墙钟代替|
|`coordinate_frame`|建议固定 `ego_right_forward_at_decision`，米、弧度|
|`ego`|当前自车世界位姿、朝向、自车纵横向速度、上一实际控制、车身半长半宽、车辆转向参数|
|`route`|公开任务路线及真实终点、当前位置关联结果；不来自场景成功标记|
|`sources`|每个车端/路侧/融合源的采集、生成、交付时间、传感器位姿、可用性；空结果和未交付必须区分|
|`objects`|跟踪目标、检测形状、当前状态、未来预测、来源和不确定性|
|`observed_occupancy`|可选接口形式的实测低障碍点云/占据；若要保留完整 V10 行为，此能力不能无声省略|

### 4.2 每个目标至少提供什么

|字段|约定及映射|
|---|---|
|`track_id`|稳定跟踪 ID；字符串通过显式映射转换为稳定整数，不能用 CARLA actor ID 查询真实状态|
|`source` / `source_track_id` / `association_id`|保留融合和单源身份及关联，避免两个源 ID 碰巧相同就当同一目标|
|`label`|V10 核心：0 车辆、1 行人、3 骑行者；原检测流程中 class 2 是交通灯相关类别，不能照另一套桥的标签表直接映射|
|`current_position_m`|当前决策时刻目标中心 `[right,forward]`；不能把 `+0.2s` 的点当当前点|
|`box`|半长、半宽、局部航向，最好提供实测四角；必须说清中心是框中心还是其他参考点|
|`forecast_times_s`|相对于当前决策时刻的时间；首轮接入匹配 0.2、0.4、…、2.0 秒|
|`trajectories_m`|`[K,T,2]`；K 为预测模式数，不是车路源数量|
|`mode_probabilities`|模式权重；不同于检测置信度，不应直接覆盖 `confidence`|
|`detection_confidence`|检测/跟踪置信度，范围 `[0,1]`|
|`sigma_m`|每模式每时刻的位置标准差；置信覆盖半径、Conformal 半径不天然等于标准差|
|`measurement_age_s`|距最后有效观测的时间；与预测生成耗时、传输时延分开|
|`valid_mask`、`source_status`|明确有效范围、缺失、过期；不要把缺数据改成零坐标或空旷道路|

尺寸和时间信息不足时应输出可定位的适配错误或明确的退化状态，不能静默补成“已观测且安全”。这些是输入边界检查，不需要在每条候选轨迹上重复运行。

### 4.3 坐标转换

TrustRisk 内部：`x = 右，y = 前`；距离 m，速度 m/s，局部航向 rad，`yaw=0` 指向前方，`yaw=atan2(right_component, forward_component)`。

CARLA 的世界点 `p`、自车位置 `o`、当前右向单位向量 `r`、前向单位向量 `f`：

```text
right   = dot(p - o, r)
forward = dot(p - o, f)
world   = o + right*r + forward*f
```

优先使用 CARLA Transform 的 `get_right_vector()` / `get_forward_vector()`，不要凭图像方向猜旋转符号。地图、预测、车身、点云和 BEV 必须共用同一时刻的变换。

原 V2XVerse `raw_waypoints` 的格式是 `[right,-forward]`；`MultiLevelDecisionManager._planner_to_trustrisk` / `_trustrisk_to_planner` 会做转换。若直接提供 `[right,+forward]`，必须显式调整 `planner_coord_order` 并同步调整输出适配，避免二次翻转。不要根据数组长度判断坐标系。

### 4.4 时间转换

当前 V10 关键时间尺度：原生仿真步长 0.05 秒，普通决策/控制保持间隔约 0.2 秒（`skip_frames=4`），未来预测间隔 0.2 秒、10 点，动态风险支持 2 秒；MPPI 控制展开 15 步，即 3 秒，后 1 秒是导航代价，**不意味着有 3 秒障碍预测保障**。

外部预测若以采集时刻 `t_capture` 为基准，先转到固定世界坐标，再查询绝对时刻 `t_decision + 0.2*i` 的预测位置，最后转到当前自车局部系。使用当时的传感器外参和采集位姿；不能直接用当前自车姿态解释过去的局部坐标。若预测本身已经对齐到决策时刻，不能再次补偿时延。

模型采样周期或预测长度不同，应按显式时间轴插值；不足 2 秒时标记不足，不能重复末点冒充有效未来。如果需要外推退化，单独记录来源、范围与不确定性，并作为集成改动验证。

### 4.5 对接现有 `TrajectoryPrediction`

最小兼容路径是：第一阶段选一个**明确记录选择规则**的模式，构造现有 `TrajectoryPrediction`；同时保留完整多模态包，避免信息被永久丢失。以下是已有字段的映射示例，不是完整在线适配器：

```python
# 输入已转换到当前 ego [right, forward]，且 future 从 +0.2s 开始。
pred = TrajectoryPrediction(
    track_id=stable_integer_id,
    label=core_label,
    positions=future_xy_10x2,
    confidence=detection_confidence,
    sigma=sigma_10,
    source="partner_fused_prediction",
    age=measurement_age_s,
    metadata={
        "half_length": box_half_length_m,
        "half_width": box_half_width_m,
        "yaw_local": box_yaw_rad,
        "speed": measured_speed_mps,
    },
)
pred.current_position = current_xy_2
```

不能把 `[K,T,2]` 直接塞进这个 dataclass；它只接收 `[T,2]`。旧 `ActorPrediction` 虽允许多模态，但管理器 `_prediction_positions` 通常只选 `selected_mode`，风险场还要求 `sigma`、`track_id` 等字段。**接口接受多模态，不等于规划已经利用多模态。**

第二阶段若要利用全部预测模式：显式扩展管理器和 `OccupancyField` 的输入映射，保留每个目标、来源、模式的身份和时间轴，明确 soft risk 与实际占据检查的模式使用规则。不能先对左右两个模式的位置求平均，生成一条模型从未预测过的中间路径。此扩展记为新的集成方法，不能宣称与原 V10 数值等价。

## 5. 必须改到的三处数据入口

### 5.1 TrustRisk 预测入口

旧 `pnp_infer_action_e2e.py` 先调用 `trust_risk_runtime[ego_i].get_predictions(...)`，由旧检测框跟踪器产生 `perception_cv` 预测，再送入 `trust_risk_decision[ego_i].step(...)`。

接入后应在这个位置改为**你方已经交付的预测**。如果只是把你方预测写入 `june_bridge` 日志，而这个调用仍生成恒速预测，实车控制仍没有用到你方的预测模型。

现有管理器调用签名应保留含义：

```python
decision = manager.step(
    raw_waypoints=nominal_waypoints_in_configured_frame,
    predictions=adapted_predictions,
    ego_speed=ego_speed_mps,
    timestamp=simulation_time_s,
    ego_actor=ego_actor,
    nominal_steer=nominal_steer,
    nominal_curvature=nominal_curvature,
    planner_target=public_navigation_target,
    planner_command=navigation_command,
    planner_resynced=route_resynced,
)
```

这只描述管理器入口；**单独调用它不会自动获得 V10**，还须完成下面的 session、判级和控制装配。

### 5.2 风险场入口

旧 `field.assemble(...)` 同时使用：

- `manager._physical_predictions`：融合预测；
- `streams.cloud`：`SourceStreams` 单独运行车端/路侧检测、跟踪得到的假设；
- `tracker._tracks` 中实测框、命中次数等信息；
- 当前自车状态和公开参考路线。

因此不能只替换 `manager.step` 的参数。还要用你方实际源数据替换 `SourceStreams.update`，或新增统一 field adapter，直接构建 `OccupancyField` 消费的 tracks。

一条 field track 至少包括：`source/id/label/xy/sigma/confidence/yaw/extent`。其中 `xy` 有当前点 `t=0` 加未来 10 点，共 11 点；`sigma` 同长度；`extent=[half_length,half_width]`；`yaw` 为同一局部系弧度。现有 `OccupancyField` 的 yaw 是单个标量，不是每个未来时刻一条航向序列，不能无改动传入 `[T]` yaw。

若采用直接 field adapter，要补齐或替换现有 `tracker._tracks`、`streams.stamps/origin/yaw/cloud.uploads` 等被预测补层和交互判定读取的接口。不要创建空 tracker、空 cloud 来绕过装配错误并称作完整接入。框来源优先使用你方实测框；旧 tracker 内若残留同 ID 框，`assemble` 可能用旧框覆盖你方提供的尺寸，需统一管理。

当前风险场按有向框分离轴距离计算占用与高斯衰减，并对多个假设取最大值；它不是已校准的真实碰撞概率。两路重复观测不能简单相加为双倍风险；是否保留单源分歧和模式概率，必须在适配说明中列明。

### 5.3 低矮静态障碍入口

V10 的 `low_obstacle_field.add_observations` 用实测车路 LiDAR 补充检测框之外的低矮障碍。只有预测目标列表通常不足以保留此能力。

可选择保留点云接口，或把你方**实测**静态占据转换为等价的 field tracks。原实现依赖车端 `lidar_pose`、路侧传感器外参、采集/交付数据和自车位姿，跨机器迁移需要显式适配。已有预测目标的占据与点云补层应避免重复生成残影；不得调用场景 actor 列表补全检测之外的障碍。

若你方暂时不提供点云/占据，先标记该模块未集成，单独报告低障碍覆盖不足，不能宣称已完成整套 V10 接入。

## 6. 判级与规划控制如何装配

### 6.1 判级与交互状态

当前实际版本为 `COMMON_THREE_LEVEL_ENCOUNTER_V2`，实现见 `R/adapter/level_persistence.py`。它包装原管理器的分类和最终 `_base__make_result`，并使用 `InteractionEpisode` 与 `ClearanceLatch`。

- 原 L1 分支被映射到 L0/L2，实际最终输出必须只有 0/2/3。
- 当前实现从所选轨迹的风险指标判断紧急性；例如 hard-relevant 目标的 TTC ≤0.8 秒，或车辆仍运动且所选轨迹不满足 collision-free。保持代码原义，不要在集成时再叠加另一套同名阈值。
- 原 L3 在非立即危险且满足代码中停车/选轨条件时可归为 L2 规划等待；制动动作并不因此自动释放。
- L2 的保持、解除依据观测与公开路线。`raw_level` 与最终 `level` 不同不代表 bug；应连同 `interaction_episode`、`transition`、`clear_seconds` 记录。
- 清场时还要连续 3 秒；时间不连续超过现有允许间隔时会重置清场计时。每个 episode/自车独立状态，开始新场景必须重置。

不要把早期 V3/V4 研究说明中的额外确认条件误当成本次冻结实现；以当前 source hash 和实际调用为准。

### 6.2 V10 规划的实际结构

L0：`NavigationCost` 是零风险接口；名义 MPPI 保留导航和车辆运动约束，TrustRisk 仍做自身风险评估。L2/保持态：`fast_round.joint_plan` 建场，`mppi_native.search` 转入 `control_coherent.search`，由公开路线和观测障碍形成约 28m 的 SE(2) 空间引导，再对横纵向控制序列做 MPPI 优化。

空间引导用于提前绕障和回归路线，不等同于最终控制；动态预测仍限 2 秒。风险激活分支采用道路偏离和回归软代价，不能因旧地图关联检查不匹配就把所有纠正动作拒绝。实际观测车身接触由 `nominal_contact.py` 按 0.05 秒名义轨迹及实际首段采样检查；不要把它描述成对所有未来行为的连续安全证明。

终点是公开任务路线的原终点；地图延长只提供路径支撑，不得生成新的任务目标。保留该语义，否则容易再次出现 98%～99% 停住或追逐不存在的后继点。

### 6.3 最终控制不能被覆盖

风险场规划结果包含同帧 `prepared_control`。原 `navigation_control.py` 会确认选中路径及 step 一致，再使用其 `steer/throttle/brake`。你方若把选中轨迹重新送入另一套 PID，可能出现“优化器预测前进、执行器实际满刹”，这已经不是原 V10 控制模型。

集成时保留唯一控制权：

1. 每决策帧计算一次最终决定和首控制；记录 `frame_id` 与选轨身份。
2. Agent 每仿真步只提交一次最终 `VehicleControl`；跳过的决策帧按既定节拍保持上一控制。
3. 明确保留原后处理：小制动归零、制动较大时去油门、紧急/hold 满刹。后处理和规划中预测的执行规则必须一致。
4. 回写实际 `steer/throttle/brake`，供下次状态和日志使用；不能只记录请求值。

迁移至不同车型或不同控制节拍时，重新校核轴距、最大转角、速度相关转向曲线、车身参考点、加减速响应和指令延迟。仅能运行，不足以证明模型匹配。

### 6.4 平台依赖与配置

旧运行链依赖 CARLA、自车 actor、公共地图、controller、agent/infer/session 结构；当前不是仿真无关 SDK。你方也是 V2XVerse/CARLA 时优先保留这些接口，只在预测与观测入口适配。平台差异较大时，需要定义 Ego/Map/Route/Control facade，再迁移 planner；不能伪造 `actor` 让接口勉强返回。

原环境参考为 Python 3.7、项目 CARLA 0.9.10 构建；基础计算使用 NumPy、SciPy、PyTorch，名义 MPPI 封装含本地保存的实现。不要为了加载一个历史文件就强制降级你方整套环境；先确认实际可用版本和冲突。源码中其他 CEM、Frenet、NMPC 文件不代表 V10 正在运行这些后端。

旧入口重要配置供迁移核对：

```text
TRUSTRISK_ENABLED=1
TRUSTRISK_MODE=perception
TRUSTRISK_COORD_ORDER=right_forward
TRUSTRISK_PLANNER_COORD_ORDER=right_negative_forward  # 原V2XVerse航点接口
TRUSTRISK_PREDICTION_DT=0.2
TRUSTRISK_PREDICTION_START_AT_ZERO=0
TRUSTRISK_PLANNER_DT=0.2
TRUSTRISK_DECISION_DT=0.2
TRUSTRISK_FIELD_PLANNER=1
DIVERSITY_LEVEL_PERSISTENCE=1
JUNE_BRIDGE_ENABLED=0  # 使用新的正式适配；不能让旧shadow透传夺回控制
```

这些键不是一套独立运行命令。`TRUSTRISK_NAV_ROUTE`、`DIVERSITY_TRIAL`、模型路径、CARLA API 和 import 路径须绑定到你方工作区。旧 `run_pairs.py` 还设置过 `TRUSTRISK_ADAPTIVE_BYPASS` 等装配变量，提取时检查完整安装顺序。不要把本机 `LD_PRELOAD`、GPU 编号、systemd 服务和硬编码模型目录复制过去。

## 7. 对方 Codex 的合并步骤与产物

### 第一步：盘点双方代码并固定基准

在你方仓库保存当前提交和可运行命令；创建集成分支。只读获取我方仓库，记录 main 的交付提交和 V10 冻结标签，运行：

```bash
python3 releases/planner_v10/verify_freeze.py
python3 docs/integration_v10/verify_handoff.py
```

这两项仅验证文件、哈希、Python 语法和示例自洽，不启动 CARLA，不证明已接入。不要对你方仓库执行 `git reset --hard` 或把双方完整仓库强行合并。

产物：`integration_inventory.md`，列出双方 Agent、检测输出、跟踪 ID、预测张量/时钟、地图路线、controller、环境版本及缺失信息。优先从实际代码和一帧输出查明，不能凭项目名称推断 HiVT/MotionNet/融合器的输出。

### 第二步：实现一个适配层，关闭旧数据替换

实现预测坐标/时间/标签/尺寸适配，以及 field tracks 和低障碍输入适配。保留你方模型加载与推理，不复制我方旧感知权重。避免新旧 tracker 同 ID 碰撞；明确谁维护目标身份和框。

产物：`input_mapping.md`，逐字段列出你方字段 → 本文契约 → 实际消费位置；列出缺失字段和明确退化行为。增加一份真实预测帧回放样本及模型版本标记，不包含未来真值。

### 第三步：装配 V10 并接通唯一控制链

按 `paired_agent` 的调用关系迁移需要的模块；导入顺序、动态封装和 manager/session 绑定只做一次。正式替换管理器输入、风险场输入和执行接口；保留 L0 无风险场、L2 持续规划、真实 L3。

产物：一个开关，如 `decision_backend=partner_original|trustrisk_v10`，默认值按你方工程约定；原策略仍可单独运行。保存迁移文件和原文件的对应表，不更改冻结策略阈值。

### 第四步：先完成短回放和小规模闭环

用同一帧输入验证：前方目标不会变到后方、左右不交换；当前点与 +0.2 秒点不同；采集延迟只补偿一次；框长宽不翻倍；有效预测确实进入 `manager._physical_predictions` 与 `field.tracks`。

重点原生检查：直线无冲突、静止障碍绕行回中、转弯横穿、低速等待后释放。确认 L0 不建场、L2 不提前退出、L3 的实际控制仍符合紧急语义。发生问题先定位输入/装配/算法哪个边界，不先调整阈值掩盖错误。

产物：`smoke_report.md`，包含一帧输入—判级—场—轨迹—实际控制完整关联，以及对应短视频。若只完成影子运行，明确标记“未接管控制”。

### 第五步：固定方法后进行整轮对比

使用同一感知预测、模型、路线、种子和场景配置，对比你方原策略与接入 V10。若采用原 21 条件，保留完整分母；不得把原 V10 的通过结果填进新集成轮次。平顺性和耗时在同输入/同协议下解释，失败不隐藏。

产物：`integration_report.md`、可运行命令、方法/环境清单、21 条件状态表、完整录像索引。至少记录零碰撞到达、碰撞、受阻、超时、停车时间、速度/加速度/jerk、L3 次数时长、L2 退出重入和规划时间 p50/p95/max。交通违规、交互完成、他车责任分析单列；不能把碰撞从原始计数删除。

## 8. 有效接入的最小证据

|核对项|必须能从代码或记录确认|
|---|---|
|预测真的被使用|同一目标的你方预测数值可追踪到 manager 输入及风险场，改变输入能影响相应风险/选轨|
|模式没有被暗中丢弃|记录输入模式数和消费模式数；单模式兼容明确写出选择规则|
|坐标与时钟正确|已知前/右点、非零自车 yaw、延迟源的转换实例；无二次延迟补偿|
|新预测不是旧 CV|日志记录预测后端和模型标识；旧 `get_predictions` 不再覆盖新结果|
|L0/L2/L3 语义正确|实际等级、场是否激活、交互未解除保持、清场 3 秒、紧急制动相互一致|
|规划控制一致|同帧 prepared、最终 applied 控制及选轨身份一致；没有第二套 PID 悄悄覆盖|
|在线不读真值|其他演员真值只进入评测日志；不得由 tracker ID 反查 actor 位置/速度/未来轨迹|
|统一方法|所有场景同参数同代码；接口迁移改动与算法改动分别记录|
|录像可核对|CARLA、BEV、等级、实际速度、RiskField 状态同步；别混合不同回放时刻|

这些证据用于证明集成正确，不要求新增层层停车条件。保持算法现有运行成本，输入校验和安装检查尽量放在适配边界或初始化。

## 9. 常见问题及排查顺序

|现象|优先检查|
|---|---|
|明明启用 V10，轨迹仍完全像旧系统|`JuneResearchBridge.motionnet_passthrough`、旧 controller 是否覆盖、实际 `RiskSession` 与 `fast_round` 是否安装|
|风险很高或总停车|坐标翻转、半长/全长、源时延二次补偿、过期 tracker 残影、模式被重复计数|
|前方障碍在 BEV 有而三维画面没有|区分“预测框”与“实测框”，核对录制/回放帧和对象生命周期；不能据此删除感知目标|
|L2 回 L0 后立刻又 L2|交互生命周期是否被每帧重建、是否使用 sim time、是否把“field接管标签”当成新的风险触发|
|直线慢或停车但没有障碍|输出控制是否再次经过错误 PID/满刹覆盖，参考路线是否只剩短片段，速度单位是否为 km/h|
|绕过后回不去或终点耗尽|原路线终点与地图支撑是否混淆、公开路线关联是否连续、空间引导是否仍安装|
|只接入预测后碎石漏检|点云/低障碍层是否丢失，外参是否对应采集时刻，而非补场景真值|
|新环境报 import/历史路径错误|先查 `R` 的已装配源和包导入，别重跑会修改源码的旧 staging 链或恢复历史结果目录|

## 10. 交付和验收约定

你方先完成代码空间合并、字段映射和小规模闭环，再提交整轮结果。需要由双方补充的是你方仓库地址/基准提交、一帧真实预测样本、车型和仿真版本、预测时间轴/坐标/类别/不确定性语义，以及启动命令。对方 Codex 可以先在自己工作区读取这些信息，确实缺失再列出具体问题。

本说明和源码参考已经核对本地 V10 调用链、78 个冻结模块哈希及源码参考清单；**尚未在你方未知的代码空间运行集成**。完成集成需要真实接到你方预测并核对最终控制，不能只以“代码已复制”“模块可 import”或“日志已写出”为完成标准。

最终保留三类可区分成果：你方感知预测改进、我方 V10 决策规划、双方集成后的系统效果。若后续更换预测多模态消费规则、风险融合规则或执行模型，单独版本化并重测，避免把接口修复和算法收益混在一起。
