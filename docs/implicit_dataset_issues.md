# implicit_pde 数据接入与来源问题台账

2026-11-25 起当前计划为 4 个标量入口，每个 5 个 seed，共 20 case／20 个关系目标。入口为 `implicit_mixed`、`laplace_disk`、`laplace_smile`、`poisson_eitech`，仍待原生验收。11-12 的 13 入口清单是历史范围，两份旧计划目录已按 11-30 的 A2 决定删除。[当前计划](benchmark_plan.md) · [旧数据删除回执](../results/planning/paper_phase2_20261113/chromatography_20261125/deletion_receipt_local.jsonl)

## IMP-TLC-SOURCE-001 已关闭

用户 11-25 确认这批模拟场归到 TLC 属于数据错误。18 个 CSV 和对应的时变、稳态注册已从当前代码树移除。TLC-Rf 通过作者原始工作簿接入实验二 HCG 提案，TLC-CC 保留数据注册。[色谱任务卡](paper/chromatography_task_card.md)

## IMP-FLOW-ADAPTER-001 旧数据范围已关闭

三个旧 NS 入口和 lid-driven 入口已经移除，流体双动量的适配缺口随这四个候选项退出当前计划。未来若接入有独立来源的稳态流体观测，需重新验证独立动量关系的锚定、候选库表达能力和压力规范。现有解析测试继续保护多场接口。

## IMP-MASK-SOURCE-001：两份EqGPT掩码来源已追回

影响`laplace_smile`与`poisson_eitech`。作者固定commit `dc35fc0ac860ff224293f01d2a62204042095127`的代码明确将`Indeterminate`视为缺失，并排除接触缺失的邻域。两份下载的作者资产与本地XLSX逐字节一致，代码SHA也与此前保留的来源记录相同。见 [作者代码](https://github.com/woshixuhao/EqGPT/blob/dc35fc0ac860ff224293f01d2a62204042095127/code/surrogate_model.py#L99-L140)。工作簿 SHA256 见 [当前加载器](../kd/dataset/_advanced.py#L84)。

本地已实现`source-masked-cartesian-v1`：只识别这个明确标记，保留全部数值零和原float64坐标/场；不补值。局部多项式的每个候选邻居必须满足端点包围矩形内所有格点均有观测，避免跨已知缺失区域估导。该规则比线段检查更保守，不是作者神经代理和边界剔除算法的逐步复现。掩码只认证离散观测支持，不认证连续物理边界或解预测。

Smile原63001行，其中18290行缺失，保留44711行；EITech原161001行，其中112634行缺失，保留48367行。原资产不改，逐划分/导数支持另列。新增代码及解析/隔离回归通过不等于真实方程科学恢复。

## 原有两个标量入口

`implicit_mixed`与`laplace_disk`继续保留原参数、种子与划分；前者描述500点而观测为501点，后者描述内半径.001而观测为.0001的差异仍留档。它们与两份掩码数据合计4个标量入口/20目标，尚需远端原生验收后才能正式提交。
