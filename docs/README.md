# 项目文档

阅读顺序：当前工作先看[开发准备](benchmark_preparation.md)，实验设计看[范围与协议](benchmark_plan.md)。
文档中的历史计数均附时间和证据；连接失败不代表远端任务完成或停止。

| 文档 | 用途 |
| --- | --- |
| [开发准备](benchmark_preparation.md) | 已完成选择、评分修复、并行验证、失败与剩余缺口 |
| [范围与协议](benchmark_plan.md) | 数据/方法覆盖、预算、并行边界与正式启动条件 |
| [运行指南](benchmark.md) | CLI、配置、设备与输出 |
| [指标](benchmark_metrics.md) | 分母、结构/系数版本、预测/轨迹、成本及辅助原型 |
| [方法卡](methods.md) | 实现变体、搜索空间、预训练、SISSO与DISCOVER适配 |
| [数据与来源](data.md) | 加载、外部资产、domain-v5、FDE和未解决来源问题 |
| [数据审计](dataset_audit.md) | 计数口径、独立性、XMind映射、逐名证据入口 |
| [服务器](server_setup.md) | 环境、持久化和部署方式 |
| [工程验收](validation.md) | 已执行的历史检查、命令与证据边界 |

本地工作入口：[研究交接](agent_handoff.md)、根目录[STATUS](../STATUS.md)。
研究材料：[论文方案](paper/research_plan.md)、[独立研究方向](paper/research_directions.md)、
原始[benchmark.xmind](benchmark.xmind)。这些是计划或原图，不是正式结果。

机器证据放在 `results/`：[数据审计](../results/dataset_audit_20261024/)、
[资产清单](../results/dataset_audit_20261024/asset_manifest.json)、
[实验一结果与复核说明](../results/analysis/experiment1_20261221/README.md)。
部分结果、研究稿和交接文件按既有规则不进入Git，公开checkout可能不含这些本地文件。
实验二见[当前实验方案和已定决策](paper/phase2_experiment_plan.md)。旧章节和研究稿见[文档路径对照](history/path_map.md)。

Sphinx API保留在 `source/`，构建入口 `make html`。源码、配置、示例、测试和命令分别在
`kd/`、`configs/`、`examples/`、`tests/`、`scripts/`。
