# TrustRisk L2 车路融合风险场规划

当前的时序格点规划、原项目CARLA和简洁Pygame BEV使用[集中说明](../风险场规划使用说明.md)。入口为`--l2-field --show-bev --no-field-window`，默认启用通过r19配对验收的新版；旧L2使用`--legacy-field-planner`。下面的浏览器、双栏窗口和旧三格结果为前期实现记录，当前验收以集中说明所链接的92格报告为准。

本功能使用项目已有的一辆车、一个 RSU、OpenCOOD 多类协同感知、TrustRisk 目标预测和 CoDriving / MotionNet 名义规划。在冻结 M2 Agent 上启用独立研发策略。P4 仍可通过原入口运行。

## 运行闭环

在第一终端启动专用 CARLA 实例。

```bash
cd ~/V2Xverse/runtime
env -u LD_LIBRARY_PATH -u LD_PRELOAD CUDA_VISIBLE_DEVICES=0 \
  ./external_paths/carla_root/CarlaUE4.sh -opengl -carla-port=41000 \
  -windowed -ResX=640 -ResY=360 -nosound
```

在第二终端载入地图并运行。载入地图会重置该实例的世界。C0 对应无注入延迟，C1 对应 RSU 包延迟 400 ms。

```bash
cd ~/V2Xverse/runtime
source ~/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python -c "import carla; c=carla.Client('127.0.0.1',41000); c.set_timeout(80); print(c.load_world('Town05').get_map().name)"
out="$PWD/results/l2_demo_$(date +%Y%m%d_%H%M%S)"
bash scripts/with_legacy_paths.sh python experiments/risk_field_decision/run_cell.py \
  --l2-field --case GHO_Q12 --condition C0 --port 41000 --view-port 8765 --out "$out"
```

打开终端输出的本机地址。视图可选择实时、最近的 L2 或任一历史决策帧。预测时刻滑块显示同一帧未来 0–2 秒的热图和各目标框。蓝、紫、黄色分别代表车端、路侧和协同预测，虚线显示目标未来位置，灰色为候选，绿色实线为本次控制器收到的时序轨迹。勾选完整候选曲线可查看各横向偏移的几何形状，两秒内实际可达的距离由速度曲线决定。L0/L1/L3 正常帧会清空风险图。若本帧先在 L2 规划、继而升级急停，则同时显示该次风险场和最终 L3 状态。实时视图服务随评测退出。

评测结束后，可以在同一个终端打开记录。服务只侦听本机，Ctrl+C 退出。若需更换端口，同时调整 URL。

```bash
python experiments/risk_field_decision/l2_field/viewer.py "$out" --port 8765
```

浏览器打开 `http://127.0.0.1:8765/?mode=l2` 可直接定位最近的 L2 场。

## 一帧怎样进入实际控制

1. OpenCOOD 对车和实际交付的 RSU 数据做特征融合。模型前向钩子读取当前协同批次的 `record_len`。冻结的 TrackManager 从多类融合框生成带身份的预测轨迹、置信度与逐时刻标准差。保留它的原始十步预测；当前工程使用恒速预测，第一预测点对应 +0.2 秒。另用既有单源头获得各端的观测、时延和不同运动假设。
2. 原生 TrustRisk 分级、合法绕行和物理否决完成后，只有 L2 调用建场。跟踪器的实测框投到本车右/前坐标，用有向框的分离轴间隙和逐时刻标准差形成相对占用势。源数据对齐至当前时刻，融合轨迹直接使用原始预测时钟；RSU 延迟按速度增大空间不确定度。多源假设取最大值，保留两端分歧。热图是点占用势，轨迹评分考虑整车尺寸。
3. 普通 L2 行驶时，沿公开导航路径生成五条平滑空间曲线，目标横移为 0、±0.45、±0.85 米，分别组合两种限速。以 0.1 秒或更细的时间间隔评估整个车身和快慢响应边界，代价包含沿途平均风险、峰值、前进距离、偏离路线与连续性。已有速度上限、车身占用、可通行路面、动力学、路径端点及原生物理复评共同约束选择。
4. 特殊行人让行、绕行承诺、低速恢复和交通灯控制继续由原生分支负责，页面显示其原因。缺少有效双源输入时停止生成新的移动轨迹；若剩余观测已预测车身接触，仍可请求受检停车或急停。常规搜索无合格解且原轨迹预测发生接触时，尝试受检停车，再按需进入 L3 全制动。地图与本车定位用于道路核验，规划不读取场景目标真值。
5. 通过复评的轨迹转换为控制器的右/负前坐标，使用选定轨迹转向并传递显式目标速度。以 `step` 关联 `field_frames.jsonl`、`M2_C*_perception.jsonl`、`*_speed_audit.jsonl`、`*_navigation_control.jsonl` 和 `*_applied_control.jsonl` 可查验预测、控制输入及车辆返回控制。结果同时保存本次 Agent 和算法文件的 SHA-256。

## 测试

```bash
cd ~/V2Xverse/runtime/experiments/risk_field_decision
source ~/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python -m unittest -v l2_field.test_field
PYTHONPATH=../../simulation/leaderboard python -m l2_field.replay \
  ../../results/decision_campaign_20261106/p4 --out /tmp/l2_field_replay.json
```

离线回放从保存的协同检测框重新运行原预测器，逐目标核对预测输出，再在历史 L2 上查询实际中心线。车辆运动不会随新的场反演。实时闭环另以 `field_audit.json` 和原生路线结果验收。[开发任务书](任务书.md)

本轮三格同版闭环、28 份回放、浏览器实测和历史对照见[验收报告](../../../results/l2_field_20261107/验收报告.md)。

## CARLA 三维回放和实时风险场窗口

在图形桌面运行上面的 `--l2-field` 评测时，CARLA 会把该次场景录入输出目录的 `carla_recording/`，同时弹出独立的“TrustRisk · 实时风险场”窗口。窗口跟随最新决策帧，默认显示 760 × 490 的白底双栏图，可直接截图。左图由同帧场景记录、实际固定 RSU 位置与 OpenDRIVE 车道构成；右图在相同坐标下显示 L2 占用势，色标固定为 0–1。关闭窗口不终止评测。仅需录制时加 `--no-field-window`。此窗口独立于浏览器，可以省略 `--view-port`。

评测结束后，在已有的空闲专用 CARLA 实例上回放。CARLA 主窗口显示模拟器重建的三维交通和自车跟随视角，旁边的风险场窗口显示该时刻的原始决策。回放默认自动播放。用 `--step` 指定起始决策步，`--paused` 将该帧定格，`--forecast-time` 指定右图的预测时距（秒）。

```bash
cd ~/V2Xverse/runtime
source ~/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python experiments/risk_field_decision/l2_field/carla_replay.py \
  results/carla_view_20261108/rtv_c0 --port 41000
```

旧的逐帧 JSON 日志可以查看风险场；原生三维回放需要同一次仿真生成的 CARLA 录像。窗口展示的是该次运行的决策记录，仿真时间和桌面墙钟时间可能不同。

实时演示可加 `--keep-field-window`，评测结束后保留桌面风险场窗口。运行时 CARLA 主窗口使用后上方跟车视角，双栏图同步刷新。

R3A 静止前车的平缓低速绕行优化通过 `--l2-field --adaptive-bypass` 启用。该入口会提前累计新鲜双端融合轨迹的静止车确认，搜索经车道拓扑核准的 9/10/12 米横移方案与明确限速，并保持绕行、侧向通过和返道过程的连续控制。诊断明细保存在运行目录的 `bypass_candidates.jsonl` 和 `early_blocker.jsonl`。

在已启动的专用 CARLA 41000 实例上复测 R3A_F01：

```bash
cd ~/V2Xverse/runtime
source ~/miniconda3/etc/profile.d/conda.sh
conda activate v2xverse
python -c "import carla; c=carla.Client('127.0.0.1',41000); c.set_timeout(80); print(c.load_world('Town05').get_map().name)"
out="$PWD/results/r3a_$(date +%Y%m%d_%H%M%S)"
bash scripts/with_legacy_paths.sh python -u experiments/risk_field_decision/run_cell.py \
  --l2-field --adaptive-bypass --case R3A_F01 --condition C0 --port 41000 \
  --keep-field-window --view-port 0 --out "$out"
```

`--view-port 0` 自动分配空闲的本机查看端口。运行命令前应等待该专用实例的上一轮评测退出。图形桌面中 CARLA 显示跟车画面，独立风险场窗口显示同一步决策；预测时刻滑块表示当前决策对未来的预测。

绕行优化保留原生 0.5 米可接受净距、车道合法性和预测车身扫掠检查。新路径按实际位姿跟踪已承诺的世界坐标曲线；车身完全进入目标车道后才结束变道。通过障碍后的返道另搜索 12 米、至多 1.2 米/秒的曲线，向实际返道方向恢复车道锚点，并保持控制权直至完整进入原车道。静止确认仍需要原生持续时间和触发距离，新增的提前累计只使用新鲜协同感知预测。

绕行承诺分支使用原生碰撞及道路门控选轨，风险场同时记录候选评分并可视化；普通 L2 分支仍由风险场优化轨迹。不能把日志中的 `native_maneuver` 计为 `field_*` 选轨。两者均可通过决策轨迹、速度审计、导航控制和最终返回控制交叉核对。

### R3A_F01 左绕拒绝的诊断

旧闭环 `results/live_demo_20261108/r3a_stop_live` 在 step 224 停车。融合预测的前车距离约 10.70 米；三条左绕速度方案都被曲率上限压成约 2.975 米/秒，实际没有慢速备选。8 米内完成约一车道横移的几何中心线虽然能绕开前车，但加上整车尺寸、预测不确定度、快慢执行边界和扫掠膨胀后，1.8 秒附近最小预测净距约 -0.092 米，低于原生 0.5 米门限。道路检查还发现急转时右后车尾越过右侧禁止跨越边界约 5 厘米。上层日志只突出 `physical_swept_footprint`，容易漏看同时存在的道路拒绝。

修正涉及真实低速候选、前向空间在排序前过滤、已承诺路径的连续跟踪、首点采样和合法车道接缝处理。另将静止确认的累计与短名义路径解耦，维持原生持续时间和 15 米触发距离，使该案例在约 12.94 米处确认前车。通过阶段仅排除已经安全分离的原静止目标造成的重复警告停车；新目标、运动目标、净距不足和硬风险仍交给原生否决。

返道阶段还修复了过早交还普通控制、复用左绕方向和方向状态被清空的问题，并单独保持返道曲线。验收同时检查原生路线、碰撞、实际车身道路覆盖，以及选定轨迹与最终控制的逐步一致性。中间一次路线 100% 完成但车身返道越界的结果已明确记为未验收；各轮状态保存在 `results/r3_optimization_20261108/trial_ledger.json`。

2026-11-08 最终验收记录为 `results/r3_optimization_20261108/c0_v12`，场景、路线和两份模型哈希与旧闭环一致。范围为 Town05、R3A_F01、C0、固定种子的一次完整闭环。

| 指标 | 原记录 | 优化复测 |
| --- | --- | --- |
| 原生状态 | Agent got blocked | Completed |
| 路线完成率 | 24.05% | 100% |
| 非准备阶段累计静止 | 31.45 秒 | 6.60 秒 |
| 碰撞 / 车身重叠 | 0 / 0 | 0 / 0 |
| 独立实际车身道路覆盖 | 未作本轮复核 | 全部覆盖 |

优化复测在 step 188 确认静止车、step 500 开始右返道、step 760 恢复 L0，累计 141 个 L2 决策帧。138 个实际横向控制决策均与最终返回控制匹配。道路原始查询有一帧空值，独立车道几何复核证明车角在合法相邻车道内，未发现实际越界。原生复评和独立最终审计全部通过，42 项回归测试通过，另有真实地图的左绕、返道和通过后让行检查。

原记录未跑完路线，因此累计静止时间只作为本场景的故障改善证据。风险场建场和评分的第 95 百分位约 4.98 毫秒，但完整感知到控制约 1.56 秒，仿真慢于墙钟；桌面窗口按实际产生的决策帧同步刷新。[独立最终审计](../../../results/r3_optimization_20261108/final_audit.json)及[各轮记录](../../../results/r3_optimization_20261108/trial_ledger.json)保留了原始指标和未通过的迭代。

查看已经完成的本次 CARLA 原生录像和风险场联动回放：

```bash
python experiments/risk_field_decision/l2_field/carla_replay.py \
  results/r3_optimization_20261108/c0_v12 --port 41000 --step 192 --paused
```

回放需使用空闲的专用世界；不能与实时评测同时占用 41000 实例。此命令将画面定格在左绕开始处。连续观看时省略 `--paused`，检查返道时可用 `--step 500`。

从同一绘图器导出论文图，可在无桌面的终端执行。路径使用运行指南中的 runtime 工作目录，将输出文件后缀改为 .png 即可导出 240 dpi 位图。

```bash
python experiments/risk_field_decision/l2_field/desktop.py \
  results/r3_optimization_20261108/c0_v12 --step 224 --forecast-time 0.8 --export R3A_F01.pdf
```
