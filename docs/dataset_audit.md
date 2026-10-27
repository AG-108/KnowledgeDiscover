# 数据覆盖与科学资格审计

审计实际执行于2026-10-22；2026-10-26整理只合并文档，未重跑加载或拟合。
原始JSON/CSV、脚本、哈希和运行记录移至
[results/dataset_audit_20261024](../results/dataset_audit_20261024/)，内容哈希不变。
详细XMind映射保留在CSV的XMind_Path/Mapping_Status/Suggested_Node及xmind_nodes.json，原图不修改。

2026-10-27已将dataset内五个方法仓库裁成数据子集，移除旧代码、权重和示例输出。
上面的历史资产账目不改写；清理清单及当前核验见[dataset整理](validation.md#dataset整理2026-10-27)。

基于2026-10-22本地代码、实际数据对象和留存终态结果审计。已解析 `docs/benchmark.xmind`，保留原有22个dataset叶子和层级，未修改原图、算法、配置、数据或实验结果。

当前最扎实的已有覆盖是**公式SR、本地多轨迹ODE、经典数值PDE**。Green、材料、波浪、湍流闭合、TLC和FDE归档扩展了资源范围，但成熟度不同；应按来源证据、加载状态、历史运行与正式就绪分别汇报。

| 口径 | 当前数量 | 应如何解释 |
|---|---:|---|
| Dataset Family | **33审计家族组** | 按源集合/方程/算子家族归组；组内有多个问题或变体，不是独立科学问题总数 |
| 统一 Registry Name | **126** | `kd.dataset.DATASET_REGISTRY`精确成员 |
| runner完整目录名 | **395** | 126 + 268公式名 + `wave_breaking`；包含test-only的rubber_test |
| 非注册辅助账目 | **36** | 5待解释/接入资产、20固定样本变体、9副本账目、2训练资源；不增加注册计数 |
| 默认声明 Instance / Target | **517 / 540** | 静态槽位，含受阻条目和PDEformer请求的20实例；不是执行完成数 |
| 本轮 Loadable | **388默认名 + 1缩小探针名** | 6名加载受阻；默认加载且可调度的实例对象491，另有1测试配对对象及1缩小探针 |
| 有历史 fit/score 的 Instance | **276** | 对应276目录名、285个实例-目标组合、2338条去重有效记录；跨方法/seed不重复计实例 |
| 本轮已认证 Benchmark Ready | **0；实际数量Unknown** | 尚未完成来源、划分/污染和协议冻结的完整认证；不表示全部数据不可用 |

33家族组的口径在 [逐名台账](../results/dataset_audit_20261024/dataset_inventory.csv) 后部逐组列出。例如ODE核心是1组内12系统，FDE是1组内7原始记录/12视图，Green是6基础算子组内23注册名，TLC是1源集合内18场。各层计数不相加为一个“数据集总数”。

原图可按以下内容汇报：

- **sr相关**：llm4ed与AI Feynmann指定资源本地未找到。项目确有268个DSO合成公式、25个固定CSV任务和12个本地ODE系统，建议单独补在现有sr/ODE分支，不能替换指定来源。ODE每系统默认6轨迹×241点；8系统有历史fit/score。
- **pde相关**：kdv、chaffe、burgers均有明确对应与历史运行；phase separation可对应源描述明确的Allen-Cahn。还应补已有Fisher、Heat、输运/变系数PDE、二阶时间wave/KG、隐式混合导数、稳态几何和PDEformer本地生成解场。
- **分数阶**：现有7原始记录形成12视图，8可加载，4因坐标/布局受阻；目前是响应拟合或整数阶PDE诊断，不能宣称已验证分数阶算子发现。徐浩/于相楠归属未确定。
- **未知方程/仿真**：粘性重力流有两工况×两时间窗；Green有6基础标签、23注册变体，导师指定“四个”仍需确认。pyqg双层闭合、WDwake尾流、CYT流体可作候选映射，具体来源/人员/稳瞬态身份待核实；不能强行填满节点。
- **未知方程/真实**：ball_drop有公开下落实验源，默认18轨迹；材料为85来源实例+1橡胶配对任务；“孙浩”和逐材料研究身份部分未核实。WaveBreaking有23记录，但帝国理工/徐浩采集链待确认。TLC有18CSV，是否真实实验及TLC-CC/TLC关系未知；钙钛矿未找到。
- **不带数据的形式**：EqGPT默认表221条、212种原样Terms，32倍增强可形成7072序列；不是7072独立方程或测试集。PDEformer/Meta原始语料未找到；现有`pdeformer_sinus`是改写数值生成器，本轮只做1个缩小加载探针。

现阶段最影响论文组织的四件事：

1. **去重与统计单位**：Green噪声/参数、FDE双视图、材料派生视图、VGS时间窗、橡胶train/test及文件副本不能按独立科学问题重复计数。23个波浪记录独立性也尚未证明。
2. **划分与先验**：seed0下21个SR公式训练/测试输入重合，其中12个全部重合；EqGPT对多个测试结构存在语料暴露。需要在Evaluation Design中明确标注，不能静默改变协议后继续沿用旧结果。
3. **能运行与科学有效分开**：6个目录名明确加载受阻；TLC稳态和WDwake等虽返回对象，几何/坐标仍不足。材料seed0只有80/85实例满足现有速率划分资格，不能把85直接当作可评测数。
4. **历史证据边界**：276个名称的历史fit/score包括258公式、8ODE和10PDE。指定10-15验收产物本地缺失；有效旧记录混有domain-v4/v5，不证明当前代码或其余扩展家族已完成正式评测。

建议导师本次确定的是：指定来源/人员节点对应哪些现有资产，哪些已有家族需要补入原图，以及哪些内容只能作为扩展候选/来源待核实展示。原图继续保持原有分类，不把其“未知方程/真实”位置当作新的科学事实。


## P1：原图节点空缺、身份与映射未确认

| 原图位置 | 当前判断 | 最小需要确认的问题 |
|---|---|---|
| sr相关/ODE/llm4ed中 | 指定来源Not Found；本地12系统另有实现 | 哪个llm4ed项目、哪个数据版本/文件？不能把本地生成器改称llm4ed |
| sr相关/AI Feynmann | Not Found | 原图指AI Feynman论文数据、SRBench子集还是其他包？当前DSO表不作替代 |
| 分数阶/徐浩 与 /于相楠 | FDE.zip存在，归属Unverified | 逐文件提供者和方程/实验说明；同一归档只计一遍 |
| 海洋双层LES | pyqg_subgrid候选 | 是否就是两个现有NetCDF？需要原项目/运行配置，不能只凭“两层”匹配 |
| 风机尾流/稳态 | 未找到独立稳态资源 | 是否另有稳态文件？不生成时间平均来填节点 |
| 风机尾流/瞬态 | wdwake候选 | TI8、401/81/126轴、物理坐标、时间单位、风机条件 |
| 四个格林函数 | 对应Green家族，但“四个”名单Unknown | 在现有6基础标签中具体指哪四个，或是否另有版本？ |
| 杨忠鑫 流体 | CYT候选 | 两个FlowFeature是否该提供者数据？CFD导出与单位说明 |
| 孙浩小球自由落体 公开数据 | 主题匹配，人员归属Unverified | 当前de Silva等公开数据是否就是导师所指资源？ |
| 帝国理工波浪破碎 徐浩 | WaveBreaking候选 | 23键与论文/试验编号、L/N、设备、尺度、提供者的对应 |
| 材料本构 徐浩 | 上游材料源家族匹配；逐研究部分核实 | 原研究材料牌号、批次、加载方式、应力单位及不同视图对应 |
| TLC-CC 与 TLC？ | 18个TLC场存在；二者关系Unknown | 缩写含义、原论文/项目、哪几份CSV属于哪一节点、实验或仿真 |
| 钙钛矿？ | Not Found | 是否有未同步数据；本轮不建议大规模新收集 |
| 不带数据的形式/PDEformer，Meta | 原始形式/预训练语料Not Found；仅本地生成器关联 | Meta具体指什么资源；原始数据包是否存在其他位置 |

`phase separation` 已有源描述明确的Allen-Cahn对应，不能因未找到Cahn-Hilliard就把整个节点写为空。相反，TLC位于导师“真实”分支并不证明其为实验数据。上述语义冲突保留注释，不重新设计原图。



## 证据与复现边界

- [逐名清单](../results/dataset_audit_20261024/dataset_inventory.csv)：431条账目、来源、变量、真值、划分、映射和限制。
- [计数](../results/dataset_audit_20261024/evidence/audit_counts.json)、
  [加载检查](../results/dataset_audit_20261024/evidence/load_checks.jsonl)、
  [历史执行](../results/dataset_audit_20261024/evidence/runtime_records.json)。
- [精确输入重合](../results/dataset_audit_20261024/evidence/exact_input_overlap.json)、
  [材料资格](../results/dataset_audit_20261024/evidence/constitutive_eligibility.json)、
  [资产哈希](../results/dataset_audit_20261024/evidence/asset_hashes.json)、
  [原图节点](../results/dataset_audit_20261024/evidence/xmind_nodes.json)。

实际执行395项loader、362资产哈希、425材料实例/seed资格和293项SR重合检查；
未训练、下载或新增评分。前三个collect_audit/inspect_sources/check_splits脚本用已有
Python3.10环境，build_inventory/verify_outputs使用标准库；原脚本随证据保留，
其硬编码旧输出位置只是历史命令，重新审计应先指定新目录，不能覆盖冻结证据。
PDEformer仅验证缩小参数(n_pde1,n_x32,n_t11)，不证明默认20方程可生成。

Executable严格要求status=ok、fit_seconds>0、score_seconds>0且至少一个有限误差；
相关记录包含不同历史协议，不能称为当前代码复现。Loadable只检查对象/主要数组，
不认证几何、来源和方程。原verification.json验证当时产物，迁移后另按逐文件哈希核对。

12个全部测试输入重合条目（seed0/noise0）：Pagie-1、R1/R2/R3、R1a/R2a/R3a、
Sine、Neat-9、GrammarVAE-1、Const-Test-1/2；另9个部分重合，数量见台账。
不能静默删除重合数据或只改seed后宣称独立。后续Green新增独立性发现见[开发准备](benchmark_preparation.md)。
