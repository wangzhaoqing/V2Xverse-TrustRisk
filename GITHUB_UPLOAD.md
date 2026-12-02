# GitHub 上传范围与恢复说明

## 本次包含

当前源码、配置、场景路线、实验任务书、冻结运行环境清单、共享冻结 M2 运行包、L2/P22/P26 等策略、运行与审计脚本、轻量统计报告、项目 Excel/Word/PPT 和论文图。PPT 中原有的内嵌演示视频保留。

为保持当前 ABI 所需的小型依赖，保留 spconv 的 Python 3.7 wheel、CARLA Python 3.7 egg 及工作树已有的编译扩展。源码和第三方许可保留。`.gitattributes` 禁止自动换行转换，避免改变冻结 SHA-256。

## 留在原机器的内容

- `runtime/dataset/` 原始数据集。
- `runtime/carla/` 服务端程序、引擎资源和地图。仓库仅带 Python 客户端 egg。
- `runtime/opencood/logs/` 模型权重、优化器状态及训练产物。配置文件保留。
- 各次仿真的原始逐帧日志、图像、CARLA 录像、生成的运行副本和大体积中间数据。
- 历史 `.git` 对象及未完成 pack、缓存、压缩证据包。
- 所有账号凭据、桌面 GitHub 密钥和临时认证文件。

这是一份当前开发快照，不是原机器约 453 GB 工作区的逐字节完整备份。未上传内容没有从原项目删除。原始实验审计或复核若要读取逐帧数据，仍需原机器归档。

## 在其他机器恢复

1. 克隆仓库，进入 `runtime/`。
2. 从原机器恢复 `carla/` 服务端，或取得与构建号 `784d9b9f` 匹配的发行包。保留 `external_paths/carla_root -> ../carla`。
3. 按原相对路径恢复 `opencood/logs/` 中感知和规划检查点。具体路径、大小及 SHA-256 见 `EXTERNAL_ASSETS.json`。模型配置还包含历史绝对路径，现有 `scripts/with_legacy_paths.sh` 用 bubblewrap 映射这些路径。
4. 根据所运行的训练、离线评测或仿真任务恢复所需 `dataset/` 数据，保留 `external_paths/data_root -> ../dataset`。并非每项在线 CARLA 测试都需要完整训练数据集。
5. 安装 NVIDIA 驱动、Conda 和 bubblewrap。执行 `bash scripts/setup_v2xverse_env.sh v2xverse`。环境名已存在时另取新名。
6. 如果机器 ABI 与仓库编译扩展不同，在匹配工具链下重建扩展，例如 `python opencood/utils/setup.py build_ext --inplace`。不要改动冻结策略以跳过源码校验。
7. 按 `使用指南.md` 启动项目专用 CARLA 41000，再运行一个新输出目录的原生场景。仅克隆源码尚不能直接复现带模型的仿真。

## 文件完整性

`WORKSPACE_MANIFEST.json` 记录上传快照中的文件哈希和符号链接，不包含自身、Git 元数据。原工作树中的现有文件按字节复制，保留原文档和冻结代码。额外顶层说明仅解释发布范围，不修改运行逻辑。原项目 Git 历史和原上游 remote 保留不变。
