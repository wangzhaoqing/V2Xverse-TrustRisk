# TrustRisk v2 最后两处缺口联合补齐 r4

唯一入口run_complete.py，绑定results/trustrisk_main_completion_r3_20261028_001738。r3新增通过6个HIGH探测候选；连同原4个共10个补位封存复用。统一清单核对发现r3将IVI三例误绑为Q11/Q12/Q13，而原r2登记替换槽为Q03/Q04/M20_C（Q13根本不在50例清单）。本包按原先登记映射校正prospective_replaces及相应证明元数据；原Case、原报告另行保存，演员路径/触发/速度/控制/检测/结果一律不变，三例证据全复用，新增运行0。SLOT_BINDING_CORRECTION.json记录前后哈希和原登记依据，不能将其解释为修改风险标签。

完成槽位绑定修正后，只剩RTV_Q11和预留GHO在线参考完成资格。恢复90、Q05三次、预留GHO8物理均不重跑。M1 T0/M2 V5与七个策略/输入模块不变，不读正式方法成绩挑选场景。

RTV旧A/B即时参考均干净，但额外0.4秒延迟参考有OBB重叠而无实际碰撞回调，不能算HIGH。最后槽预登记A/B两候选，采用已通过RTV_K02_A的5.7m/s初始工况、完整路径和目标速度，仅释放进度固定±0.4m。原两次未决记录保留；仍需3次即时干净、3次延迟目标接触、3次无干预接触及C1输入参考记录，不把OBB重叠改判碰撞，不放宽确认/道路判据。

GHO上轮在4m终点延续构造前的原生点查询检查被拒，未开始新在线参考。此次保留原始查询结果；若原始查询不满足原车道定位，按原布局固定road34/lane-3/s195精确查询，再核对固定OpenDRIVE、原端点XY/高度、原生道路/车道/里程/方向与0.25m一致性。不做最近邻车道搜索、不搬动演员、不变更原路线或评分。参考4m同车道延续仍须原生唯一Driving后继验证；3份旧物理参考必须止于未改变的终点减速区之前，方可继续复用8物理。新在线参考和3次延迟参考仍需实跑。API依据：https://carla.readthedocs.io/en/0.9.10/python_api/#carlamap 。终点构造若仍不符则写REFERENCE_ENDPOINT_ANCHOR.json并合并缺口，不中途抹去其他资格。

r3在路线发布前中止，新6个补位并没有公开路线记录；因此明确绑定r2祖先的84条公开路线，已匹配的直接复用，仅缺失或Case哈希不匹配的作只读原生插值检查。这一步不生成演员、不加载模型、不重跑已通过场景。

## 执行

新资格最多29格：最多8物理、21在线；通过A跳过B。通过全部50实例、每类3LOW/4BOUNDARY/3HIGH、留出及路线门后自动进入400格主实验。恢复新增0。当前主实验仍0/400，不能将本地测试或开发探测当正式结果。

将压缩包放Ubuntu V2Xverse根目录，Town05/41000独占空闲运行COMMANDS.txt两条单行命令。保留完整r3结果和r2祖先results/trustrisk_main_completion_r2_20261027_212738目录，包含服务器原始点云，不以review压缩包替代原始目录。程序核对父封存、原源码和模型、10个已通过补位和84条公开路线，不重载地图或清理外来演员。

中断后原参数、原RUN加--resume；已封存任务不重跑，失败不自动重试。回传最后打印的_review_*.tar.gz；重点输出summary.json、REFERENCE_ENDPOINT_ANCHOR.json、NEW_ROUTE_SCREEN.json、freeze/FREEZE_REPORT.json及资格通过后才有的formal_main/summary.json。

当前候选唯一依据PENDING_BANK.json（2例），封存补位依据SEALED_BANK.json（10例）。历史R3_SCOPE、旧候选和historical_test_joint_r3.py只作沿革审查，当前测试入口是原54项回归和test_joint_r4七项。新资格、精确原生端点查询和新路线完成仍待CARLA验证，不作事先通过承诺。
