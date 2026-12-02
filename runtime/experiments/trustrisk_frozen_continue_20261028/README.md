# TrustRisk v2 冻结主实验续跑（2026-10-28）

五类资格已全部通过，每类3LOW/4BOUNDARY/3HIGH、总50实例、400登记任务均已冻结。r4正式矩阵已尝试51格：50格有效完成，1格原生主终点未决，349格尚未执行。恢复90继续按旧演员版本封存。本包只改变续跑记账与调度，不修改原r4包、冻结50例、路线、控制、模型、参数或评价器，不再做场景校准。

## 原未决格保持原样

GHO_Q06_M0_C0先出现3帧采样OBB重叠，再出现目标下坠，主回调只有target与static.road接触，原生输出不完整，故主碰撞终点为unknown。不能把它改成无碰撞/安全，也不能仅凭这些记录判定与方法无关的独立基础设施故障。本包保留全部原记录，不重试该格，不作因果改判或排除。原50格（包括2个有效碰撞结果、1个阻塞结果）逐值保留，不因表现差而删样。有关缺失证据与配对覆盖的处理依据原冻结STATISTICS_DRAFT/METRIC_PROTOCOL，原文摘录在CONTINUATION_PROTOCOL.json。

## 执行范围

沿用原MAIN_QUALIFICATION.json和RUN_MATRIX_400.json，按原顺序从GHO_Q06_M1_C0继续剩余349个不同任务。通过原run_matrix_v2.validate核验冻结证据和原r4包；直接调用冻结runtime/run_method_cell.py、原Case与M1 T0，不能绕过方法/来源校验。原50格和未决格均不重跑，恢复新增0，自动重试0。

同类目标static碰撞终点只有在其余原运行检查均通过、唯一失败项是valid_scene、清理已核验且原生主碰撞为unknown时，才单列未决并继续其他未执行任务。其他执行/来源/设备/证据失败仍停机保留审核，绝不删除失败后重启原任务。有效的碰撞/阻塞/超时始终作为方法结果保留。

输出summary.json分别列planned、attempted、valid_completed、retained_unresolved、pending和fully_paired_instances。即便最终400格都尝试，也不能把399有效+1未决写成400有效；不填碰撞零值，不作总体优越性结论。未决格保留待后续审计，不妨碍先采集其余条件。若有未决，all_primary_endpoints_complete与inference_comparison_ready保持false。

## 文件与命令

必须保留原trustrisk_main_completion_20261028_r4包及完整results/trustrisk_main_completion_r4_20261028_021930目录，包含服务器原始点云，不能用review压缩包代替完整父目录。新输出目录按引用继承50格，不复制大体积原始数据；父目录是新结果的永久依赖，继续保留。程序不修改父目录/原冻结包。

Town05/41000独占空闲，执行COMMANDS.txt两条单行命令。本包不加载地图、不删除外来演员。中断后原参数原RUN加--resume；新续跑结果、原50格和未决分类均重新核对，未封存任务必须审核，不能自动重试或改分。最后回传打印的_review_*.tar.gz。

本地验证：8项针对真实50格/51次尝试的测试、Python3.7解析、原400矩阵冻结校验、50份原生终点与任务完成评价独立重算通过；新CARLA/GPU运行0。测试夹具仅作验证，不是新实验结果。
