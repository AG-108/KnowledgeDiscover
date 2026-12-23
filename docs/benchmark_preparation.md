# 开发准备、实测结果与待办

11-25 更新：误标 TLC 的场数据已移除，implicit 计划剩四个标量入口／20 目标。早期范围及验证记录见下文。真实色谱作为实验二 SR 候选。[问题台账](implicit_dataset_issues.md) · [色谱任务卡](paper/chromatography_task_card.md)

2026-11-10用户新授权已撤回全部旧成绩，并采用fit-only-v3计时与expression-fast-v4评分进行一次全分母复现。当前状态以[STATUS.md](../STATUS.md)、[新协议/实现报告](../results/planning/benchmark_restart_20261110/report.md)及有效批次登记为准。下文带日期进度与“旧终态不重跑”描述均为历史背景，不能当作本次授权或有效成绩；本代新终态仍不自动重试。旧入口完整备份在本轮entry_before。


11月10日新用户授权ND/EqGPT/Green开发调优：[新协议与实际部署](../results/planning/finetune_20261110/report.md)。stage31已准备16配置/16新输入，96开发作业排队，实际调优拟合0，等待stage30原队列完成；预算不变、旧正式终态不重跑、不按主表分数选参数。此为正式曝光后的探索性开发版本，确认集仍用于开发选择，不称独立正式测试。E2E已对应NeurIPS2022官方End-to-End Transformer；目前公共评分故障不构成直接换模型的充分证据，条件替代保留独立方法身份。

更新：2026-11-10；保存现场09:48:40北京时间。ND三核心×5的15正式终态全部ok，441证据/78封存输入已独立审计；结构恢复和积分未认证。E2E按用户新授权开发score300已执行，第一项仍超时，定位为公共SymPy代数化简；新开发score3600已结束，第一项评分1766秒后-11崩溃，正式预算不变。EqGPT新PINN真实原生500轮通过，15正式已完成并审计；Green Python版600新F/U已生成，五算子500对匹配原输入、stage30全50预检及两方法原生通过；Green-DSO25已实际提交、13项终态（13ok），Basis25等待；周期原MAT支持K11而不是假定K3，10项待确认。implicit正式0、PDE-Net合法正式配对0仍需逐条件解决。详见[最新实质报告](../results/planning/resolve_confirmed_20261110/report.md)与根[STATUS.md](../STATUS.md)。

当前串行队列：stage27 E2E开发已退出（原85正式0）→stage28 EqGPT PINN15已实际提交→stage30两Green方法各自原生已通过，DSO正式25已提交、Basis25在后串行，原周期10项保持未准入。目前EqGPT15已闭合，Green-DSO正式占唯一槽，E2E已退出，两方法原生通过，DSO正式25已提交、13项终态（13ok），Basis25等待；不能提前记实际提交。所有控制器已存在，不重启或重复部署。准备/哈希/导出/全预检竞争已记录，不作严格隔离吞吐结论。

ND：v2/order3与默认legacy/order2分版本；15ok只说明执行完成。残差覆盖约88.1%–94.1%，结构恢复not_certified、积分abstain。target+每case一次准备CPU69.98s。EqGPT新真实原生fit26.0182s、500轮PINN完成、残差覆盖1；辅助gate误查表格字段的false已由既有PDE证据复核，无重跑或精度筛选。开发支持恢复0，不认证科学结构。

Green：6×100新F/U数值生成通过，256点Nyström GP/谱配点的Python适配，与原Chebfun身份分开；两离散阶和独立solve_bvp检查通过预声明门槛。追加原输入BVP核验后，只有五算子500对匹配；周期K3新100对不配保留原MAT。原输入数值推断K11但生成谱系未认证，具体补10项方案已询问用户，未默认批准。stage29在0拟合时撤销，stage30只冻五算子50项，完整原60范围中仍有10未准入。旧F/U/资产保留，原60训练/20验证、新100测试；旧20留出只作暴露诊断，5seed共用新批。原推荐参数未调优，12个实际CUDA作业已核对。两方法当前容器原生均通过；DSO正式25已提交、13项终态（13ok），Basis25等待。新11+既有相关78，共89个不同测试通过，重叠次数不相加。

旧stage21/22共240终态（202ok/34error/4score-timeout）在旧主机完成，5476证据独立审计；不重跑。stage23 LLM-SR20ok及11月9日12:16:12真实服务清理已审计，保留原Llama-3.1-8B-Instruct/revision0e9e39f249a16976918f6564b8830bc894c89659。其整窗/target成本重叠不相加。
ODE原935RHS=920ok/12error/3score-timeout；PhySO原3失败是score300，不是证实fit耗尽；SymbolicGPT无候选失败保持，不能归为共享预算饥饿。原始分数与ln辅助8方法320系统680RHS/6数值标记分开，主表不回写。

全268公式×10方法×5seed原协议：760关闭、12640未提交。沿原目录CPU24起、四活跃神经/DSCV10起、LLM10起、E2E6起继续；新主机必要原生/预检后分块，不按正式成绩选题。E2E旧暂停已解除，本轮新SR仍未提交。保留实际输入重合标签，不设无重合排名、不声称预训练未暴露。
implicit仍待当前容器原生/合法几何和非平凡关系核验；混合导数与已验证观测box不凭空变成完整物理边界。PDE-Net仍需二维规则时变/周期边界/端点/演化通道证据，合法正式配对0。

以下为有明确日期的历史开发证据，不能当作本次运行或当前队列状态。

<a id="progress"></a>

## 历史开发批次完成快照（2026-10-30）

10月30日完整取回并独立审计：**414/414终态，剩余0项**；六批作业元组、排名、推荐及完成审计一致。
总计315 ok、86 partial、9 timeout、4 error，完成不代表全部成功。
控制器记录完成于10月26日00:32台北时间；10月25日328/414与324/414均为历史快照。

| 神经批次 | 10月30日归档终态 | 原始状态 / 推荐有效性 |
| --- | ---: | --- |
| DSO SR | 68/68 | 68 ok；18/18确认有效 | PhySO SR | 68/68 | 65 ok、3评分超时；18/18有效 |
| SymbolicGPT SR | 68/68 | 64 ok、4控制配置error；18/18有效 |
| DSO ODE | 70/70 | 28 ok、42 partial；推荐candidate2，18/30 RHS有效 |
| PhySO ODE | 70/70 | 52 ok、12 partial、6 timeout；推荐candidate1，27/30 RHS有效 |
| SymbolicGPT ODE | 70/70 | 38 ok、32 partial；推荐candidate1，19/30 RHS有效 |

保留原323终态、六协议、1125份冻结源码；旧269终态同样逐哈希不变。
原控制器已退出，恢复控制器通过主机/PID创建时间/命令行确认。只迁移实际CPU绑定，
另存execution_job_42019.json并在supervision记录实际策略，canonical job与摘要不变。
唯一未提交PhySO作业6a14cc947d12dda75a62的六份原文件（含physo.log）保全后执行attempt2，
现为ok。已有终态含失败不重试。原中断成本未知，不能记0或声称连续同硬件计时。
缺失Julia默认Project.toml按原哈希恢复后环境验证一致，失败校验记录保留。

## 已完成的开发选择

以下均为用于选配置的开发结果，确认集包含初筛种子，不能冒称独立正式测试。
低误差不证明结构正确，有限成功中位数不能忽略失败覆盖率。

| 方法键 | 结构恢复 | 系数恢复 | NRMSE 中位数 | 当前判断 / 下一步 |
| --- | --- | --- | --- | --- |
| `pdefind` | 18/18 | 18/18 | 3.265e-6 | normalized STRidge、坐标项、紧凑库已筛选；可进入正式数据配对预检与配置冻结 |
| `pysindy` | 18/18 | 18/18 | 3.263e-6 | PDE 配置保留；ODE v6选中二次多项式+三角库，30/30有效、结构12/30；ODE开发筛选完成 |
| `weakform` | 18/18 | 18/18 | 3.432e-6 | 弱形式支撑/稀疏参数及坐标项已筛选；可进入冻结前预检 |
| `sga` | 18/18 | 18/18 | 0.001151 | 深5、宽3、种群20、100代、strict division；可进入冻结前预检，保留适配标记 |
| `sindy` | 18/18 | 18/18 | 3.263e-6 | 新选 compact+坐标除法库，阈值0.005；ODE v6选中状态除法库，30/30有效、结构12/30；两任务开发筛选完成 |
| `dlga` | 13/18 | 11/18 | 0.007263 | 网络、优化、GA 与扩展候选库已筛选；可进入冻结前预检，保留导数/结构质量差异 |
| `deepmod` | 7/18 | 7/18 | 0.01966 | IDT新68项全部ok；选中紧凑库、坐标项、32×32网络、阈值0.02；开发选择完成，仍需正式配对预检 |
| `dscv` | 6/18 | 6/18 | 0.04930 | 非有限候选卡死已修复；v3 全68次正常返回；PDE 参数已选，SR/ODE选择和原证据已恢复；ODE85ok终态/封存已独立审计，保留能力限制 |
| `spr` | 1/18 | 0/18 | 0.2657 | v3 全68次正常返回；已完成预算/参数筛选，结构恢复偏弱，需复核 PINN 导数和搜索预算分配 |
| `eqgpt` | 3/18 | 0/18 | 0.2023 | 旧无PINN历史开发成绩；新PINN真实原生已通过，正式15已闭合并审计，旧新版本分开 |



CPU SR四方法共272终态（268 ok、SISSO候选6的4 error）；各推荐18/18有效。
CPU ODE-SR共350终态：三方法原批210、gplearn独占70、PySR70均完成无遗漏/重复。
最终选择只用独占gplearn及其余三方法共280项，原gplearn70项保留为重叠诊断。

| ODE方法 | 推荐配置摘要 | 有效RHS | 原结构 / 系数<0.01 | 有效NRMSE中位数 |
| --- | --- | ---: | --- | ---: |
| gplearn | 控制配置 | 30/30 | 6/30；4/30 | 0.111640 |
| Operon | 种群1000、长度25、常数优化50步 | 30/30 | 1/30；1/30 | 0.000152372 |
| SISSO | 维度1、rung1、筛选宽度10 | 30/30 | 0/30；0/30 | 0.258988 |
| PySR | 500迭代、8种群、maxsize20、parsimony0.0001 | 27/30 | 8/30；7/30 | 0.000104076 |

PySR缺少的三RHS均为chaotic的末尾d(z)/dt，系统共享300秒被前两项耗尽；
不是三个独立进程崩溃。ODE种子确认已从错误笛卡尔积修为配对，8项回归通过；
PySR新增不可变probe_seconds后12项回归通过，60秒真实探针1/2有效达到原门槛。
旧v4-sparse错误批23终态和无效CPU诊断保留、不合并。

神经SR推荐：DSO控制配置；PhySO三自由常数/batch128/长度16；
SymbolicGPT corpus300/conditioning256/pretrain_time_fraction0.4。
原结构恢复依次2/18、1/18、0/18；原系数<0.01同数；有效NRMSE中位数
0.101278、0.223338、0.251007。PhySO三超时均发生在评分阶段，精确瓶颈未定位；
SymbolicGPT四错误均为控制配置零候选。推荐模板必须结合实际search_space，
例如PhySO实际fixed constants为空，不能照抄模板[1.0]。

<a id="protocol"></a>

## 当前开发协议与实现差异

SR uses the same six generated formula families, 512 training and 256 independent
validation points, seeds 71821–71823. ODE uses the same five generated systems,
10 trajectories × 241 points, zero observation noise, within-trajectory
derivatives and 25% whole-trajectory holdout, seeds 61729–61731. Fit seeds 0–2
are paired with data seeds, not crossed. References are withheld from fitting.
Generated families can overlap broad benchmark families; confirmation is still
development selection and includes the screening seed.

Each method/task has a full-profile control plus seven reproducibly sampled
settings. SR has 32 screening + 36 confirmation jobs; ODE has 40 + 30. Fit
budgets remain 60 and 300 seconds. All RHS in an ODE job share that budget.
Selection first minimizes failures, then validation log-NRMSE plus 0.1 token
complexity; missing predictions remain in the denominator. Structural and
coefficient diagnostics are not selection objectives. Three methods across
both tasks total 414 selection jobs, plus six separate 60-second deployment
probes at candidate 1. A passing probe needs one finite prediction, not exact
recovery or whole-system success. Failed probes block that method/task's run.

The shared declared grammar is add/sub/mul/div/sin/cos/exp/log/sqrt/const.
Native protected operators and constant optimizers remain method-specific:

| Method | Candidate controls | Adaptation and limitation |
| --- | --- | --- |
| DSO | batch 64/128, maximum length 16/24, risk fraction 0.05/0.1; two million sample ceiling | Repository PyTorch port of the TensorFlow method; original numerical fidelity is not established. Constants are fitted from training data. |
| PhySO | 1/3 free constants, batch 64/128, maximum length 16/24 | All units are dimensionless; no physical units are inferred. Grid hard minimum length is 1, allowing linear RHS expressions; the original control retains its prior and no free constants. Initial values are an ordered numeric vector, matching the installed argument handler. |
| SymbolicGPT | corpus 300/1000, conditioning points 128/256, pretraining time fraction 0.4/0.6; 200 candidate ceiling | Fresh synthetic-corpus pretraining per fit is charged to fit time; no external checkpoint or reuse across RHS. Conditioning caps do not reduce constant-fitting/scoring rows. This is not the original pretrained evaluation protocol. |

The GPU slot reserves CUDA device 0 and four CPU cores. DSO/SymbolicGPT execute
on CUDA; PhySO evaluates expressions on CPU within the reserved slot. The frozen neural controller runs its selection jobs serially. Other preparation may run concurrently as explicitly authorized, with resource overlap recorded. CPUs16–19/72–75 share physical cores. Python, numpy and torch are seeded; CUDA
execution is not promised to be bitwise deterministic. Protocols record
effective devices, candidate parameters, assets, source/environment identity
and the actual resource policy. Recommendations include these bindings.



Green v4两方法共144/144 ok，各推荐12/12有效；GreenBasis推荐degree0/rcond1e-10。
GreenDSO推荐模板cpu与实际CUDA job有差异，冻结必须以生效值为准。
进一步审计发现六基础数据集各100列跨seed0/1/2均已参与训练/早停/选择，
全局未使用列为0。原划分内部互斥，但不能称为选参后全局未见测试；需有来源的新forcing/响应，
或明确缩小为重复划分开发诊断。仅换seed不能生成独立观测。

<a id="scoring"></a>

## 有理式评分v2

独立 `preformal_20261025_idt_metric_v2/source` 的1126文件核验，服务器
Python3.10.21、NumPy2.0.2、SymPy1.13.1：**107 passed、14 warnings、46.31秒**。
续跑包装器5项隔离检查通过。本地8项解析回归及冻结源码反例对照通过。
两个共同分母符号/倍数反例旧误差2、1修为0；结构v1、严格微小偏置规则不变。
旧神经续跑仍用v1，原分数、失败和推荐没有回写。规范见[指标](benchmark_metrics.md)。

修改：expression.py的多项式分母首项归一化与版本参数；runner失败行/CSV及aggregate分版；
calibrate_ode_sindy_development.evaluate_job保存逐RHS版本；两个测试文件。
全量复评分尚未执行。后续只在新衍生结果中绑定原终态哈希、评分源码/环境/版本。
已知反例修复不是一般代数等价、定义域等价或算法发现能力提高的证明。

```text
python -m pytest -q tests/test_expression_metrics.py tests/test_run_benchmark.py tests/test_calibrate_ode_sindy_development.py tests/test_calibrate_neural_development.py --junitxml=../pytest.xml
```

<a id="parallel"></a>

## 已实际完成的并行准备

用户明确允许准备阶段并行。本次把独占调度要求限定到需要独占证据的实验，
原神经队列照常运行，准备作业在独立目录记录资源共享：

`/2501001sjlkff1/pdebench/experiments/preformal_20261025_idt_parallel_dev_v1`

| 作业 | 10月25日实际观察到的结果 | 验证范围 |
| --- | --- | --- |
| `e2e_probe_v1` | 真实checkpoint加载、CUDA推理和留出评分返回ok；12.63秒外层耗时 | 部署探针，非配置选择；结构恢复0 |
| `llmsr_probe_v1` | 临时vLLM服务就绪，4次HTTP 200，4次候选接受，无重试/解析拒绝/超时 | 实际生成和评估链路；训练MSE 0.06236不是留出成绩 |
| `dscv_qualification_v1` | 125 passed、2 failed，完整保留 | 发现一项测试断言问题及SR训练错误继承PDE状态变量约束 |
| `dscv_qualification_v2` | **128 passed、17 warnings、60.37秒** | 固定预测、原生拟合、PDE兼容及runner回归 |
| `dscv_probe_v1` | SR及ODE短程训练探针结果已取回并核验哈希 | SR与ODE两个RHS均ok，结构恢复均0；只是部署准备证据 |

E2E使用独立metric-v2快照，checkpoint为 `/opt/kd/assets/e2e/model1.pt`，
374775977字节，SHA256为
`169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91`。
生成多项式开发数据seed71821，512训练/256测试；限制200输入点、10个精修候选，
`stop_refinement_after=1`。本次结果使用NoRef预测路径；不能声称常数精修全面验证。
预训练数据来源/重叠仍待审计。执行窗口22:15:20–22:15:32，记录重叠神经作业
`40a7fcfe064dd755f494`。

LLM-SR使用本机实际revision目录
`/opt/kd/assets/llmsr/Llama-3.1-8B-Instruct/0e9e39f249a16976918f6564b8830bc894c89659`，
四份权重分片的完整SHA256已计算并写入远端assets.json；本轮未独立与上游预期哈希逐项比对。
vLLM0.10.2、localhost10005、max-model-len4096、GPU利用率上限0.80、max-num-seqs4、
seed0、enforce-eager。服务约22:23:03就绪，22:23:24完成四请求。
脚本在finally中核对自己创建的进程身份并清理，随后观察GPU回到4 MiB；
这描述10月25日清理时状态，今天端口/进程状态未能重新读取。



DISCOVER固定预测及SR约束适配的实现说明见[方法卡](methods.md#discover-regression)。
修改文件：regression_predictor.py、program.py、stridge.py、run_benchmark.py及
tests/test_dscv_regression_predictor.py。v2快照1128文件核验，overlay SHA256
`63a9a89eca44b09047fd9fcce886b23e7fba8f2319fe5556b13930387872045d`。
原v1的125 passed/2 failed保留；修复后128 passed、17 warnings、60.37秒。
八项新测试覆盖原生拟合/解析oracle、固定预测不接触测试标签、全精度/归一化、
截距、protected运算、无效点分母和PDE约束。仍须多函数族及短训练结果验证。

```text
python -m pytest -q tests/test_dscv_regression_predictor.py tests/test_dscv_numerics.py tests/test_dscv_adapter.py tests/test_discover_pde_export.py tests/test_run_benchmark.py --junitxml=../pytest.xml
python scripts/check_llmsr_backbone.py --server --calls 4
```

真实命令、cwd及环境以各job.json/tests.json为准。并行作业CPU60/61与4/5共享核心，
限制单数值线程；execution记录起止时间及overlapping_neural_trials。
计时和固定预算搜索可能受竞争影响，不作为独占性能证据。

## 保留失败与历史修复的必要解释

- 10月22日首轮608项开发全部收尾；DSCV/SPR/SGA/EqGPT的失败保留。
  DSO最后一步跨deadline测试曾重复失败，repair_v3回归151 passed/1 skipped后解除该门槛。
- SGA修复保护除法对共享叶子的原地修改；新候选明确使用strict division，这是候选域适配。
- EqGPT显式导出保留原生拟合系数并限制演化RHS语法；不含原论文最终PINN精修，
  历史v2开发成绩保留，当前暂停，不把先验暴露解释为未知结构泛化。
- DISCOVER/SPR曾因非有限候选进入lstsq卡死；求解前拒绝非有限矩阵，不删除观测行。
  167 passed/1 skipped后独立v3两方法136/136 ok，原超时和诊断保留。
- SINDy/PySINDy ODE v1–v4分别发生收集、倒数特征、阶段计时、未测试候选进入排名问题；
  v5与v6分开保存，v6关闭开发选择不使用的通用代数化简，98项回归、140/140 ok。
- 神经驱动v1为17 passed/1 failed；v2通过18项后真实探针发现split缺失及PhySO常数格式问题；
  v3修复后19项回归和六探针通过。失败不混入算法准确率，不抹去原日志。

<a id="remaining"></a>

## 逐方法开发证据与剩余科学缺口

本表保留开发阶段证据；实际提交/完成进度以本页开头和STATUS为准，不能将旧开发待办解释成当前尚未启动。

| 方法键 | 已有证据 | 本轮正式实验缺口 |
| --- | --- | --- |
| `sisso` | SR 68/68终态，64 ok、4 error；选中配置18/18有效；ODE70项完成，推荐30/30 RHS有效 | ODE85及SR前24公式已关闭；后续目录块待预检/当前容器准入，结构评分小偏置影响仍需复核 |
| `physo` | SR68项完成，65 ok/3评分超时；推荐3自由常数、batch128、长度16，18/18确认有效；ODE探针通过 | ODE82ok/3score-timeout已独立核验；评分具体瓶颈未定位，仍为无量纲适配 |
| `symbolicgpt` | SR68项完成，64 ok/4控制配置无有效候选；推荐18/18确认有效；ODE探针通过 | ODE73ok/12无有效候选error已独立核验；逐fit预训练计入预算 |
| `gplearn` | SR 68/68 ok；选中配置18/18有效；ODE独占70项完成，推荐原控制配置、30/30 RHS有效 | ODE85及SR前24公式已关闭；后续目录块待准入，旧资源重叠批次保留为诊断 |
| `pysr` | SR 68/68 ok；ODE70项完成，推荐27/30 RHS有效 | 原开发三个chaotic末尾RHS共享预算耗尽仍保留；正式逐RHS300协议已另版执行，ODE85及SR前24已关闭；有理式系数评分待复核 |
| `pyoperon` | SR 68/68 ok；选中配置18/18有效；ODE70项完成，推荐30/30 RHS有效 | ODE85及SR前24公式已关闭；后续目录块待准入，低预测误差与严格结构指标差异需解释 |
| `dso` | SR68/68 ok，推荐控制配置18/18确认有效；10月25日已审计ODE70/70（28 ok、42 partial），推荐18/30 RHS有效 | 移植版与原实现的数值保真对照仍欠缺 |
| `e2e` | 10月25日真实checkpoint加载、CUDA推理与留出评分ok | SR已选；ODE85预检通过，score90/300开发失败保留，授权score3600诊断已执行，第一项score1766s后-11错误、第二项ok，原85正式0；评分新版本方案待确认；预训练暴露未知 |
| `llmsr` | ODE85终态与1586份证据已独立审计；服务实际清理与额外占槽成本已闭环 | stage23公式SR20已最终闭合且真实清理已独立核验；新批次清理逻辑9项测试通过 |
| `pdefind_nd` | 多维/二阶时间/坐标基接口已有接入与测试 | 三核心统一v2/order3正式15ok已独立审计；不代表所有高阶/变系数任务，结构/积分仍未认证 |
| `implicit_pde` | 隐式/稳态方程适配和约束检查已实现 | 混合导数库、稀疏/零空间阈值校准；合法几何、已知源和非平凡关系的配对确认 |
| `pdenet` | 运行时可用，适配器限定二维周期网格 | 尚无已验收的正式数据配对，先解决适用性再做数值调参 |
| `green_dso` | v4共72/72 ok；选中配置12/12复核有效，组合审计通过 | 600生成对中五算子500对匹配、50全预检通过；12个原CUDA作业已核对；周期10项待算子身份确认，等待原生 |
| `green_basis` | v4共72/72 ok；选中degree=0、rcond=1e-10，12/12复核有效 | 新独立测试批已准备，当前仅六原算子；原degree0/rcond1e-10保持，等待当前容器原生 |



另需：推进冻结目录SR余块；E2E扩时已授权、ND首批15已闭合，隐式几何/源条件继续逐项核验；
PDE-Net保留台账51配对中26不适用、13来源受阻、12任务不支持，尚无supported正式配对。
不占拟合槽的准备可继续并行，并记录与运行的竞争；正式启动条件见[计划](benchmark_plan.md)。

<a id="evidence"></a>

## 可核验的原始证据

| 证据 | 范围 / 归档SHA256 |
| --- | --- |
| [ODE汇总](../results/calibration/session_recovery_20261024/completed_ode_sr_summary.json) | 350终态，最终选择280；完整取回2215文件，归档bb38b3c5e0e613b8cbc7a27d1cdef9621625f540bd3e0f54db54d485dbdacb6f |
| [神经SR汇总](../results/calibration/session_recovery_20261024/completed_neural_sr_summary.json) | 10月24日22:48归档269终态、2183文件；d2159cf1d05619c27499ea575f446508c97dba8d78e83c379175b2562345a75a |
| [恢复审计](../results/calibration/session_recovery_20261025/neural_recovery_audit_20261025T135324Z.json) | 324终态、2637文件；3d4e0231c1e9c2c635adfbe25db81363a7e83c3891d2fdf2124890f6cd92921b |
| [系数版本对照](../results/calibration/session_recovery_20261025/coefficient_metric_v2_diagnostic.json) | 旧模块字节身份、反例、聚合版本隔离 |
| [Green跨seed审计](../results/calibration/session_recovery_20261025/green_cross_seed_holdout_audit.json) | 144唯一job/result，六数据集无全局未用列 |
| [10月23日开发证据](../results/calibration/preformal_20261023_idt/) | PDE迁移/修复、SINDy、SR、原失败、测试、源码manifest与协议 |
| [10月26日连接记录](../results/calibration/session_recovery_20261026/) | DNS失败、超时和连接关闭，不能据此判断作业停止 |

10月30日神经与并行批次证据归档已取回，4746个成员哈希一致；414项独立审计完成。
DISCOVER短探针SR NRMSE为0.5602116867，ODE两个RHS为0.0738736508/0.4482300591，
结构恢复均0；保留资源重叠记录，不作为独立正式成绩或隔离吞吐证据。
完整命令、源码核验、推荐与限制见[新容器恢复审计](../results/calibration/session_recovery_20261030/report.md)。
上述10月开发证据保持历史身份；当前适配器准入与正式分块以本页开头为准，禁止凭历史PID发信号或重跑已有终态。

11月5日准备的SR280项中，E2E20尚未实际提交（旧暂停已解除）；其他260现为stage21/22已关闭240、stage23最终20ok。

11月5日晚间ND本地0拟合设计分析：旧两初值在等行数预算下合并，v2条件数约289–294但仍有1近零方向，当时ND正式0；其后stage24首批15已于11月10日接续闭合，旧设计证据不回写。见[诊断](../results/planning/nd_stacked_design_20261105/report.md)。

11月10日最终EqGPT证据：[340文件/78封存输入独立审计](../results/planning/resolve_confirmed_20261110/eqgpt_final_independent_audit.json)。15执行ok；残差13全有限、2部分有限（NRMSE未知），支持/系数恢复均0、15积分均缺元数据弃权。去重CPU453.79秒、GPU预留wall451.94秒。Green两方法原生均通过；DSO正式25已提交，最新快照13项终态（13ok）；Basis25已准入等待。

E2E评分隔离已有未启用实现：expression_guard.py及同级私有worker，20新+8既有指标测试共28个不同测试通过，含受控子进程段错误/超时及旧指标一致性；保留表达式检查通过。未接入benchmark或部署正式新评分，科学协议选择仍待确认。Green实际准入及25项真实提交已独立核验，见[36份准入审计](../results/planning/resolve_confirmed_20261110/green_admission_independent_audit.json)。
