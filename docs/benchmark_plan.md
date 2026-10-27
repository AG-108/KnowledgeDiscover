# Benchmark 范围与实验协议

更新：2026-10-26。**新正式矩阵尚未冻结或启动，EqGPT继续暂缓。**
本页只保存协议和范围；实测进展与未决条件统一见[开发准备](benchmark_preparation.md)，
实时恢复入口见本地[研究交接](agent_handoff.md)。工程验收见[validation](validation.md)。
下文目录数来自2026-10-21/22审计，不是当前运行完成数；来源和证据边界见[数据审计](dataset_audit.md)。
代码、配置或评分改动使用新身份，不能覆盖旧冻结结果。

## 已确认的比较规则

### D1. 公平性 = 统一资源配置 + 统一 wall-clock 上限 T（按 target 计）

- 每个 target 的 fit 时间上限为 T；case 的 fit 硬上限总额 = n_targets × (T + grace)，
  准备与评分另计，不用一个覆盖所有阶段的 case 计时器。
- 能随时返回当前最优解的方法（GP、PySR、Operon、DSO、DSCV、LLM-SR、PhySO）接收软截止时间，
  到时返回当前最优表达式，记 `stop_reason=time_limit`；超过 T + grace 强制终止，记 `status=timeout`。
- 方法内部预算使用冻结的推荐配置（优先上游默认/官方推荐值），T 是所有方法共同的外部上限。
- 结果评分（预测与指标计算）不计入 T，单独设上限。

### D2. 资源与并行

正式实验按CPU/GPU资源配置分别比较，每target采用四个真实物理核心及冻结内存上限。
GPU方法独占声明的设备；vLLM服务的CPU/GPU和子进程成本计入LLM-SR。
CPU/GPU线程、CPU秒、峰值RSS和GPU占用wall秒均保存；实际编号在部署时核验。
CPU16–19与72–75、当前容器4–7与60–63分别共享物理核心，不能当作两个独占槽。
用户已明确准备阶段可并行，记录争用及重叠，不把独占要求套到所有代码/部署准备。
容器最长48小时的限制应重新在线核验；以可完成分块的安全窗口派发。

### D3. 调参规则 (a)：不针对数据集调参

- 每个方法、每类任务（SR / ODE / PDE）只有一套配置；主表内禁止 per-dataset override。
- 配置来源：上游默认或官方推荐；与上游不同的值必须在 [方法卡片](methods.md) 中说明理由。
- 2026-10-05 用户明确授权四方法在不相交的独立合成开发数据上调整参数，
  当时四方法的专项校准门槛为结构恢复与系数误差 `<1e-5`，随后冻结每方法、每任务的一套配置；
  试验与失败记录全部保留，不以正式测试响应或参考方程选择参数。
  该历史门槛不扩展成所有方法必须高恢复率才准入的规则。细节见 [四方法校准](methods.md#four-method-calibration-variants-2026-10-05)；当前开发选择见准备记录。
- 函数集/算子库属于任务说明（语法），不算调参：SR 使用数据集发布的 `function_set`
  （`search_space_policy=declared`）；Core ODE 需预先声明**一套对 8 个系统共用**的语法
  （按系统声明会泄露真值）。`declared_plus_reference` 为 oracle 诊断，永不进主表。
- 规则 (b)（每方法最多 K 套配置、训练集 CV 选择）留作后续。

### D4. 预训练与 LLM 方法进主表，另附对照组

- E2E、SymbolicGPT、LLM-SR 与其他方法同表，加列标注"预训练先验 / LLM"，附污染风险说明。
  预训练成本不计入单题预算；SymbolicGPT 逐 fit 训练计入。
- LLM-SR 主表条目：1000 调用为内部预算，T 生效，跑不完记 `time_limit`。
- 对照组：严格 1000 调用、不设 T（仅 43200 s 安全网），与 LLM-SRBench 设置对照，
  配置为 `configs/benchmark/llmsr_llama31_8b_1k.json`。


## 1. 要运行的 baseline 和任务

按科学任务分别出表；所有登记数据进入覆盖台账。方法适用性由其当前 adapter 决定，效果差不作为删除方法或数据集的理由。

| 任务 | 拟使用的 baseline | 数据范围 |
| --- | --- | --- |
| 代数 SR、响应预测、本构、闭合 | DISCOVER (`dscv`)、DSO、E2E、SymbolicGPT、gplearn、PhySO、PySR、SISSO、LLM-SR、Operon (`pyoperon`)：10 个 | 268 个公式任务；25 个文件型 SR；7 个 FDE 响应；4 个独立本构入口；3 个闭合入口，共 307 个训练入口 |
| ODE | 上述 10 个，加 SINDy、PySINDy：12 个 | 8 个 Core ODE 主测试系统；ball_drop 观测扩展；另有 4 个开发系统 |
| 一维显式 PDE | PDE-FIND、SINDy、PySINDy、WSINDy (`weakform`)、DLGA、DeepMoD、DISCOVER、SPR、SGA；EqGPT暂缓（库存共10个） | 下表中满足一维、标量、一阶时间导数与网格条件的数据；pdefind_nd 另作相同数据上的观测方程对照 |
| 多维、二阶时间、变系数 PDE | `pdefind_nd` | 对应下表的显式方程子轨；候选库需要先补齐并校准 |
| 隐式与稳态 PDE | `implicit_pde` | implicit_mixed、12 个稳态入口；具备几何依据后运行 |
| 二维时间推进 | PDE-Net (`pdenet`) | 仅经核实的二维均匀周期网格，按联合系统预算单列；目前没有已验收的正式数据配对 |
| Green 算子识别 | `green_dso`、`green_basis` | 23 个变体：6 个基础任务、15 个噪声变体、2 个参数变体 |

全体共 **24 个不同方法键**。SINDy 使用原生 STLSQ，PySINDy 使用 SR3，保留为两个实现；不因旧结果相似而合并。DSCV/SPR/SGA/EqGPT 也保留，先修复接口或训练问题，正式运行后的失败照常报告。

Core ODE 主测试：`damped_oscillator`、`pendulum`、`duffing`、`van_der_pol`、`sir`、`fitzhugh_nagumo`、`rational`、`robertson`，均有 `ode_core_` 前缀，共 17 个 RHS。开发系统为 `oscillator`、`population`、`chaotic`、`brusselator`；不作为独立主测试。

SR 的 268 个公式是覆盖候选上限。旧计划曾声明 Livermore2 子集作开发用途，但未找到完整使用名单；正式独立测试清单需要先对照历史调参日志。已用于调参的公式仍报告结果，并标为开发或已使用基准。

## 2. PDE 全名单与运行分组

以下合计 **39 个时变 PDE 登记名 + 12 个稳态登记名**，不再只选曾得到有限残差的 10 个。

表中“一维组”指上一节的 10 个一维方法；ND 指 pdefind_nd，IP 指 implicit_pde。这是根据当前代码制定的配对方案，实际网格、实例和运行时仍需服务器逐项预检。

| 分组 | 完整数据集名称 | 拟配对方法及条件 |
| --- | --- | --- |
| 标准一维方程，8 个 | `burgers`, `burgers_sine`, `kdv`, `chafee-infante`, `allen_cahn`, `convection_diffusion`, `PDE_divide`, `PDE_compound` | 一维组；ND 单列对照。先核实参考项、系数及候选库可表示性 |
| 一维开发数据，2 个 | `fisher`, `fisher_linear` | 一维组、ND；保留开发成绩，不混入独立测试 |
| 一维观测扩展，7 个 | `heat`, `tlc_burgers1d`, `vgs_I_0-100`, `vgs_I_100-200`, `vgs_II_0-1000`, `vgs_II_1000-2000`, `wave_breaking` | 一维组、ND；先核验均匀网格/投影。缺参考方程的条目只报观测泛化误差，不凭名称补造真值 |
| 多维显式，4 个 | `advection_diffusion`, `burgers2d`, `tlc_heat_longtime`, `tlc_heat_multiscale_lesspoints` | ND；PDE-Net 另需证实二维周期边界，不能从“可加载”推断可用 |
| 二阶时间，2 个 | `klein_gordon`, `wave` | ND，目标为 u_tt；不强行交给 u_t adapter |
| 变系数，2 个 | `parametric_burgers`, `parametric_convection_diffusion` | ND，预先声明坐标函数库；当前空 coordinate_basis 不够 |
| 生成方程族，1 个入口 | `pdeformer_sinus` | 20 个生成方程逐实例登记；先验证未知系数函数的表示与评分，不能直接按普通常系数 PDE 收入排名 |
| 混合导数隐式，1 个 | `implicit_mixed` | IP；显式检查 u_xt 与非平凡关系 |
| FDE 场的整数阶诊断，5 个 | `fde_convection_diffusion_pde`, `fde_ground_water_flow_pde`, `fde_pt_fade_pde`, `fde_pt_fde_pde`, `fde_tsfade_fft_pde` | 一维组/ND，IP 仅在其 method_view 合法时使用；前两者需显式坐标与布局。报告的是整数阶关系诊断，不是已恢复分数阶算子 |
| 几何或目标依据待补，7 个 | `tlc_burgers2d`, `tlc_heat_complex`, `tlc_heat_darcy`, `tlc_heat_multiscale`, `tlc_ns_long`, `tlc_wave_darcy`, `wdwake` | 保留覆盖项与阻塞原因。显式多维优先 ND；wave_darcy 先确认时间阶数、系数及接口。PDE-Net 还需周期边界证据 |
| 已有几何描述的稳态，1 个 | `laplace_disk` | IP；检验极坐标观测到物理导数的计算及空间块留出 |
| 几何依据待补的稳态，11 个 | `laplace_smile`, `poisson_eitech`, `tlc_steady_lid_driven`, `tlc_steady_ns2d`, `tlc_steady_ns_0_obstacle`, `tlc_steady_ns_4_obstacle`, `tlc_steady_poisson1_cg_data`, `tlc_steady_poisson_3d`, `tlc_steady_poisson_boltzmann2d`, `tlc_steady_poisson_classic`, `tlc_steady_poisson_manyarea` | IP；有效区域、孔洞、接口或源项补齐后运行，不能把缺失区域插值成有效观测 |

未注册的 PDE 资产也保留：`diffusion_raw`（布局/坐标未确认）、`beam`（导数阶数待确认）、`pde_compound_eqgpt`（来源符号冲突）。这三项不能因不在 runner 注册表就消失；目前作为待接入项。

实例分母单独展开：WaveBreaking 有 23 条记录，PDEformer 默认 20 个方程；多场数据按实际独立方程或联合系统计预算。VGS 的 4 个窗口属于 2 个物理家族，FDE 响应和 PDE 视图共享观测，不能视为完全独立系统重复加权。

## 3. 配置与候选库如何确定

沿用每方法、每任务一套冻结配置，不按正式数据集改阈值、网络或库。不同维度/时间阶数的任务语法先声明；如果需要独立子轨配置，需在该子轨协议中显式登记，不隐藏在 per-dataset override 中。当前 `core_ode_track.json` 的 overrides 已为空，不再沿用清理前的逐系统阶数描述。

先验证库能构造必要类型的项，再调数值参数。一维显式 PDE 的统一候选类型至少覆盖：

`1, u, u², u³, u_x, u_xx, u_xxx, u·u_x, u·u_xx, u_x²`。

这是待冻结的任务语法，不把每道题的真实支持集交给模型。compact/extended、最高阶数与坐标项的选择只使用开发数据。径向项如 `u_x/x` 用固定的坐标有效性规则处理奇点，不按参考答案启用。弱形式方法须给出对应分部积分实现；不能把点导数回归结果改名为 WSINDy。

| PDE 方法 | 调参和候选库重点 | 候选设计时的限制（实际完成情况见准备记录） |
| --- | --- | --- |
| PDE-FIND | normalized STRidge；threshold 候选 0.001/0.005/0.02，ridge 1e-8/1e-6/1e-4，7/9 点差分；compact/extended | 默认仍为 legacy、绝对 threshold=0.05；启用改版必须写入实际配置 |
| SINDy | 2/3 阶多项式、稀疏阈值、归一化及去偏系数重估 | 原生多项式库不自动具备坐标除法、sin 或有理结构；扩展时标记改版 |
| PySINDy | SR3/L0：lambda 0.0005/0.005/0.05，nu 0.1/1；共享 PDE 库、支持集与系数重估 | 检查导出的微小冗余项、实际迭代收敛与阈值尺度 |
| WSINDy | 支撑宽度 0.08/0.12/0.18、稀疏权衡、弱测试函数数；三次状态项和三阶空间导数 | 坐标项需包含系数导数的乘积规则；保留弱形式方法本身 |
| DLGA | 观测归一化、32/64 宽网络、Adam/观测 LBFGS、GA 搜索预算及复杂度罚项 | 先检查网络在观测和导数上的质量，再检查 GA；不是只延长代数。候选项需覆盖非线性扩散与梯度平方 |
| DeepMoD | scheduled 变体、32/64 宽网络、warmup/稀疏更新间隔、归一化阈值 | 默认仍为 legacy，full 网络末层隐藏宽度为 1；必须核验稀疏估计器实际更新及末次系数重拟合 |
| DISCOVER | 三阶导数与乘积/幂语法、表达式长度、搜索 batch/迭代预算 | 排查常数/零解偏好、表达式导出与留出评分；保留失败记录 |
| SPR | 与 DISCOVER 对齐的语法，PINN 预训练/交替训练/搜索预算分配 | 同一 300 秒内明确每阶段成本；不能大部分时间用于无有效产出的预训练 |
| SGA | 树深/宽、种群/代数、复杂度罚项、导数尺度与候选有效性 | SVD/数值问题先定位为实现或数据问题；原生搜索分数不能直接当正式 AIC |
| EqGPT | token 语法、采样/常数优化、代理训练比例 | 核对预训练资产和方程重叠；当前实现未含原论文最终 PINN 精修，记录实现变体 |
| pdefind_nd | spatial_order、库项、阈值、坐标函数基、邻域/样本数 | 默认 spatial_order=2 不包含 KdV 三阶导数；当前库缺部分非线性扩散乘积。不能仅增加 max_terms 就声称补齐库 |
| implicit_pde | 混合导数库、max_terms、null_tolerance、已知源约束及归一化 | 拒绝零式、自复制及共同趋零因子；多条同样成立关系单独报告 |
| PDE-Net | 差分阶数/核、训练步数、稀疏阈值、时间步 rollout | 先找到边界和维度合法的配对；无合法配对时明确“当前覆盖 0”，不伪造一维试验 |

以上数值是搜索候选，不是已经选好的最优参数。每套组合都记录实际库、超参数、种子、耗时与结果；不做全参数笛卡尔积。

其余方法也执行校准：

| 方法 | SR / ODE 校准内容 |
| --- | --- |
| DISCOVER、DSO | 算子映射、常数优化、搜索 batch/表达式长度；核验训练与留出预测接口 |
| gplearn | 函数集映射、树深、种群、简约惩罚与常数能力 |
| PySR | 一元/二元语法、复杂度约束、种群、常数优化；四核 Julia 运行时 |
| Operon | 算子集、树长度/深度、局部常数优化、种群；四线程 |
| SISSO | 描述符算子、递归深度、筛选数、最终维数；验证原生候选池限制 |
| PhySO | 自由常数、表达式长度、batch、常数优化；无单位证据时保留 dimensionless 标记 |
| SymbolicGPT | 生成语料的语法、训练/采样/常数拟合时间比例；逐 fit 训练成本计入预算 |
| E2E | 固定 checkpoint、合法 token、采样/beam、常数精修与输入缩放；预训练来源独立记录 |
| LLM-SR | 固定 backbone/prompt/算子约束，候选评估和采样设置；vLLM 与搜索共占 GPU 槽 |
| SINDy、PySINDy | ODE 共用语法，状态/导数尺度、阈值与稀疏优化器；原生库无法表示的结构明确记录 |
| Green-DSO、Green-basis | 核函数语法/基阶数、常数拟合；按整条 forcing 划分训练/验证/测试 |

SR 主轨沿用发布的 function_set；另行扩展语法时作为新协议，不能根据每题参考式补算子。ODE 统一语法覆盖多项式、三角及有理函数；无法实现该语法的原生版本保留其能力标记，扩展版单列。模型复杂度的选择必须惩罚无收益的多余项，不能只挑最小训练残差。

开发数据覆盖多种行为：SR 的多项式/三角/指数/有理表达式；ODE 的非线性、振荡及刚性；PDE 的对流、扩散、色散、反应、非线性扩散及坐标系数。使用与测试资产分开的生成方程、初值/轨迹和随机种子。旧的单个多项式行波验收不足以代表这些任务。

建议分两轮：每方法/任务先筛最多 8 套配置，4 个开发实例、seed 0、每 target 60 秒；前 2 套再在 6 个开发实例、seeds 0–2、300 秒下比较。按事先固定的验证误差与复杂度准则选一套全局配置，开发集结构/系数用于独立验收。所有失败和试验预算保留。各任务族需要在开跑前冻结具体开发实例和选择公式；不能看正式测试成绩后改公式或库。

## 4. 不再遗漏数据的执行方式

本轮静态核对结果：

| 项目 | 数量 |
| --- | ---: |
| runner 登记名 | 395：SR 308、ODE 13、PDE 39、steady_pde 12、Green 23 |
| 可独立调度入口 | 394；rubber_test 只与 rubber_train 配对 |
| opt-in 登记名 | 61 |
| 额外资产台账 | 36：5 个待接入、20 个固定样本变体、9 个副本、2 个训练资产 |
| 全覆盖台账 | 431 条 |
| 完整名称 × 方法核对表 | 395 × 24 = 9,480 行，包括不适用配对 |
| 按任务类型声明的配对 | 每 seed 3,791 个；尚含维度/语义不适用者，不能作为实际训练数 |

已定位漏集机制：`build_experiments(datasets=["*"])` 过滤 opt_in；默认 benchmark.json 的 tasks 没有 green；旧 core_main_candidate 仅列 268 SR + 8 ODE + 3 PDE。正式方案使用**显式名称列表**，同时核对注册表和未接入资产，不依靠通配符代表“全部”。

生成物位于 `results/planning/formal_next/`：

- `coverage_ledger.csv`：全部 431 条，含角色、要求、文件存在性、实例/target 数。
- `baseline_dataset_matrix.csv`：全部 9,480 对，保留不适用、待预检、配对测试等状态。
- `scope_proposal.json`：显式数据名、24 方法及任务映射、5 seeds、300 秒和待完成条件；这是范围提案，不是启动配置。
- `current_resolved_defaults.json`：当前代码实际解析的参数，用于检查“以为启用”和“实际启用”的差异；不代表冻结推荐值。
- `dataset_inventory.json`、`audit_summary.json`：机器可核对的目录证据。

启动前再展开全部 instance/target，满足“预期目标 = 待运行 + 已有终态 + 明确不适用/阻塞”。运行中保留 error/timeout/resource_limit；报告明确成功率分母。新增数据名若未进入清单，比较 catalog 与显式列表时必须报出，而不是默认跳过。

## 5. 正式协议及启动条件

正式实验拟沿用 **seeds 0–4、每 target 300 秒**，基础场数据不额外加噪。Green 的既有噪声/参数变体保留自己的协议，不能和无噪声结果混平均。新的噪声、分辨率及预算敏感性扫描另立矩阵。

数据生成 seed 和算法 seed 分开冻结；特别是 PDEformer 当前 loader 默认继承 case seed，需要在配置中固定 data seed，并让所有方法读取同一份生成数据。训练/验证/测试按完整轨迹或时空块划分，导数模板不跨分区。测试响应及参考方程只进入评估。

正式资源拟保留每fit四个物理核、28 GB、GPU方法独占一张GPU；启动前核验拓扑和实际配额。逻辑CPU编号不相交不证明物理核独立。开发准备允许并行，记录共享资源和重叠时段；受争用影响的限时搜索不称为独占计时比较。容器有效期需在线确认。

同一主表使用同一评分定义、相同观测划分及数值导数协议。旧 PDE 残差与 ND/隐式归一化不同，先分别成表；若增加共同 RHS 评分，需验证后发布新指标版本。每题参考方程走同一评估流程，判断离散误差下限。结构恢复、系数误差、留出误差、成本与失败数同时报告；无真值任务不给恢复率。

配置冻结需要交付实际参数 JSON、候选库展开表、开发试验/选择记录、来源和实现变体、数据/代码/环境哈希。冻结后才生成正式队列。队列大于旧的 250 次 PDE 补跑：仅 268 SR × 10 方法 × 5 seeds 就是 13,400 次拟合，另有 Core ODE 的 1,020 次 RHS 拟合；不能沿用旧的 4–8 小时估计，需服务器测速后按槽位计算工期。



## 冻结前尚需交付

1. 各方法/任务的实际生效参数、候选库、选择记录和实现差异；模板参数不能替代运行配置。
2. 独立测试与先验暴露台账；Green需新forcing证据，SR历史开发使用名单需要核对。
3. 全部dataset/instance/target配对与明确分母，来源阻塞和不适用单列。
4. 同版评分、观察切分、导数协议及参考误差下限；SR/ODE系数v2不可混入旧v1均值。
5. 实际物理核/GPU/服务资源、逐target预算、数据种子和算法种子、源码及环境/资产哈希。
6. 完成上述工作后才生成新正式队列；低恢复率本身不是删除baseline的理由。

## 尚有价值的工程问题

- source_fingerprint仍较保守，报告脚本/未用配置变化也可能阻断旧身份校验；旧批次使用原快照。
  仅出现实际维护成本后再版本化范围，不建立未经需求验证的依赖图或多层缓存。
- 首次终态即时保存；派生报告刷新仅在测得延迟或积压后节流。历史0.13–0.28秒测量
  不代表新大批次性能；psutil可能漏短命进程、RSS共享页可能重复计费，保留测量覆盖说明。
- DSO移植数值保真、预训练重叠、评分超时栈定位、极大标签的误差溢出、DLGA空式分类、
  SGA搜索分数与AIC字段、真实训练似然来源等需逐项复核，不能把历史问题一律认作已修复。
- 方法预算污染case身份和表达式反向导入已于10月21日收敛处理：SPR预算只改变39个SPR
  case，其余3752个不变；15164对构造差分、10项回归通过。详见[工程验收](validation.md#工程记录)。
- PIC未通过排名验证；物理可信度缺专家标签和judge对照。验证价值后再扩展。
- 新噪声、稀疏、OOD和anytime研究另立协议；AI Feynman/SINDy-PI尚未集成。
