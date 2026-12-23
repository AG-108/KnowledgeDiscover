# Data and external assets

当前工程验收见 [验收摘要](validation.md)，来源条件见 [待解决问题](data.md#source-issues)。本地开发树数据协议 `domain-v5`；服务器冻结实验仍为 `domain-v4`，两者不混用。新增轨指标 2.3；本地修复范围见[domain-v5 接入修复](#domain-v5-接入修复2026-10-11)。

The public checkout includes the existing small fixtures in `kd/dataset/data/`,
the SR benchmark definitions, generated Core ODE systems and the PDEformer sinus
generator. These support bounded examples without the full experiment collection.
Catalog registration does not mean an external file is present.

The [asset manifest](../results/dataset_audit_20261024/asset_manifest.json) records local assets and byte aliases.
Current physical task types and implementation boundaries are summarized in
[validation](validation.md). The author chromatography workbooks are documented in the [task card](paper/chromatography_task_card.md). Green operators use integral-response discovery with whole-forcing holdout.

Data protocol `domain-v5` retains the `domain-v4` separation of physical task labels from numerical dispatch.
CYT uses spatial-block holdouts. Benchmark solid tasks expand source curves or
material/study identifiers into separate instances and hold out strain rates;
the low-level solid loaders retain pooled raw tables for inspection. These raw
tables must not be fitted as a single unidentified material law. Hardening's
pre-matched DIF stays in raw data but is excluded from benchmark predictors.

Export current and pending tasks, source availability and expanded fit counts:

~~~bash
python scripts/export_dataset_inventory.py --expand-instances --output-dir results/dataset_inventory
~~~

The JSON/CSV ledger includes opt-in Green/file SR/pyqg, blocked source identities and PDE geometry, duplicates and training assets. Optional `--sha256` hashes the
referenced files. Counts include unsupported combinations and are not a frozen
formal experiment plan.

## Optional data layout

Paths below are relative to `kd/dataset/`. Obtain the corresponding original
research data or a verified experiment archive and restore this exact layout.
Keep source citations, original licenses and checksums with downloaded assets.
Loaders do not automatically download or fabricate replacements.
The [directory guide](../kd/dataset/README.md) describes `data-subsets-v2`.

| Local path | Used by |
| --- | --- |
| `data/ball_drop/Ball_drops_data.xls` and `balls.txt` in the same directory | ball_drop |
| `data/solid/data_rubber/{train,test}/*.xlsx` | rubber_train / rubber_test |
| `data/solid/data_DIF/*.xlsx` | solid_dif |
| `data/solid/data_strain_stress/*.xlsx` | solid_strain_stress |
| `data/solid/saved_data_hardening_strain_rate/*.pkl` | solid_hardening |
| `data/cyt/{FlatPlate_lk0.215andPplus,NACA0012_Re4e5_MLen_BEST}/FlowFeature.dat` | cyt_flatplate / cyt_naca0012 |
| `data/vgs/vgs_{I,II}_<window>.dat` | Four VGS windows; exact names in `kd.dataset._base._VGS_CASE_CONFIG` |
| `data/chromatography/*.xlsx` | Opt-in `chromatography_rf` and `chromatography_cc` for physical holdout |
| `data/wdwake/TI8_U.npy` and `TI8_V.npy` in the same directory | wdwake |
| `data/wave_breaking/WaveBreaking.pkl` | wave_breaking instances |
| `data/dso/*.csv` | Fixed regression observations and benchmark/grammar definitions |
| `data/green/*.mat` and `data/green/data2/*.mat` | 23 opt-in Green operator names in 6 families via green_dso / green_basis; two data2 byte variants remain unregistered pending source identity |
| `data/pyqg/*.nc` | Opt-in pyqg_subgrid offline two-layer closure regression; run0 train / run1 test; online stability unverified |
| `data/eqgpt/<case>/` and `data/eqgpt/handbook/` | Mixed evolution/steady PDE assets and training handbook; some fields duplicate registered fixtures, others unregistered |
| `data/symbolicgpt/{configs,experiments}/` | Equation generation settings, not independent test observations |
| `data/fde/*.{mat,dat}` and `data/fde/reference/fade_plot_3d.py` | Opt-in FDE: five response records; the same three space-time fields also cover all 13 PDE adapters. Two DAT fields require explicit coordinates. See [FDE notes](data.md#fde) |

Ball-drop data accompanies *Discovery of Physics from Data: Universal Laws and
Discrepancies*. The solid-data snapshot accompanies *Beyond empirical models:
Discovering constitutive laws in solids with graph-based equation discovery*;
its local snapshot retains the original license. CYT, VGS, WDwake and
WaveBreaking source URLs/revisions are not yet recorded consistently. Obtain a
verified source/archive before claiming a fully reproducible public data release.
This checkout does not provide download URLs for those unverified snapshots.

Five upstream method repositories were reduced to data subsets on 2026-10-27,
then all optional data were organized into the source directories above.
Maintained model ports remain in `kd/model/`. Upstream implementations, obsolete
weights, installation files, illustrations and EqGPT example results were deleted.
Original data bytes, licenses and attribution remain; source notes accompany the subsets.
Green retains all 26 MAT and two NetCDF files; EqGPT retains every field, description,
handbook and vocabulary; DSO retains all 89 fixed-sample CSVs and two definitions.
SymbolicGPT contains eight generation configurations, not downloaded observation
corpora. Its definitions are retained as training provenance. Ball-drop observations
and labels remain. FDE's archive and coordinate-reference script remain intact
under `data/fde/`. Old repository-shaped directories and compatibility links are absent.

The [cleanup manifest](../results/dataset_cleanup_20261027/manifest.json) records
every original path, size, SHA256 and action. The [migration map](../results/dataset_cleanup_20261027/layout.json)
records 381 moved files. The 431 registered/pending inventory rows still bind to
the same 362 source files at their mapped paths; data bytes were checked.
Loader `root=` still denotes a replacement `kd/dataset` root, with `data/...`
beneath it. Path/source identities change; old batches require their frozen tree.
The historical [asset manifest](../results/dataset_audit_20261024/asset_manifest.json)
continues to describe the earlier snapshot, including now-removed model assets.
Do not overwrite it or infer that all listed assets still exist. Current extraction
evidence is in [the cleanup validation](validation.md#dataset整理2026-10-27).
Duplicates, parameter/noise variants and training corpora remain distinct from
independent test tasks. Data presence does not establish verified source revisions
or redistribution rights.

## Availability checks and tests

~~~bash
python run_benchmark.py --list
python run_benchmark.py --dry-run
python -m pytest -q -rs
~~~

External-data integration tests have explicit `external_data` markers. Missing
assets yield a skip with the required path; present but invalid data still fails
its real assertions. A full-data workstation can require every asset:

~~~bash
python -m pytest -q --require-external-data
~~~

A fresh-clone run with external-data skips is not full dataset validation.
No-fit compatibility and fitting results must be reported separately. Repository
cleanup preserves external data, final experiment results and unfinished worker data.

## Checkpoints and private settings

E2E needs a separately obtained source checkout and trusted checkpoint with a
verified SHA256; see [the E2E card](methods.md#e2e-official-pretrained-adapter). Keep assets under
`external/` and `checkpoints/` or outside the repository. Store credentials in
local environment variables or ignored `.env` files. Raw results, model binaries
and archives are excluded from commits.

A1/A2 来源、资格、同源观测与协议迁移见 [验收记录](validation.md)；
旧 domain-v1/v2/v3/v4 与本地 domain-v5 结果不混用，来源不足尚未正式就绪。

## domain-v5 接入修复（2026-10-11）

本地 `domain-v5` / `benchmark-identity-v2` 的修复不替换服务器冻结实验；runner 修复后的运行使用新输出身份，`domain-v4` 旧结果只作历史记录读取。

- `kd/benchmark_capabilities.py` 集中声明 PDE 适配器支持的目标形式、时间阶数、空间维数、通道、网格与边界要求；预检、目标准备和实际执行共用同一检查。
- Wave / Klein–Gordon 使用 `pdefind_nd` 的 `u_tt` 目标，implicit_mixed 使用 `implicit_pde`；旧入口返回 `method_unsupported`。这是 runner 适配限制，不能据此判断 DLGA、EqGPT 原生方法没有二阶能力。
- 失败目标保留声明、元数据、真值和恢复资格。普通旧 PDE 入口以一个 `PDE` 作为预算单位，方程声明另存为 `equation_targets`；高级入口独立执行各方程目标，预检与执行使用相同目标身份。
- 普通 SGA PDE 与 FDE 导出带拟合系数、默认项和生成项的 RHS，原生树展示文本单独保留；导出失败标为错误并停止数值评分。
- PDE-Net 保留原始网格与已验证边界元数据，使用实际各轴间距，拒绝将辅助压力场自动当作演化目标。
- 高级 PDE 短时序切分至少保留 5 帧训练、3 帧测试和 2 帧间隔；不为短记录降低支持量要求。
- 完整预检模式（`--check-compatibility --compatibility-mode full`，PDE/稳态范围见 `configs/benchmark/dataset_preflight.json`）逐 seed、实例、目标记录加载、准备、方法能力、实例资格与运行依赖。兼容只说明这些检查通过，`fit_evidence=not_run`，不是原生拟合成功的证据。
- 固体 seed 0 的 5 个实例记为 `instance_ineligible` 并保留在目标分母中：DIF `Lin(HRB335)_2016_u`（训练目标恒定）；strain_stress 与 hardening 的 Cadoni core/peripheral 各 2 个（应变率组不足）。

输入身份：合成 SR 的 `function_sets.csv`、rubber_train 的官方测试 Excel、WaveBreaking 使用的 `kd/dataset/_domain.py`、EqGPT 词表和手册均进入指纹；语法表与 DSO 固定提交 `8348d5b08d1eef6170fdbfd222a492ded990ea12` 的对应文件逐字节一致。外部数据根目录和自定义公式表按实际读取文件绑定；同内容路径迁移可恢复，不同根目录的同名文件不会相互覆盖。自定义公式内容与认证定义不同时，取消继承的来源认证和参考真值，主轨准入拒绝该输入。

资产角色：Diffusion 原始文本登记为待接入；20 对 DSO 固定 CSV 登记为固定样本变体，Nguyen-1 与 Test-1 的别名关系保留，均不增加独立拟合权重。资产分类另区分语法、定义、模型、配置、图片和上游结果。清单含 455 份可用资产，没有未归属的观测资产；“已归属”包含有阻塞原因的待接入条目，不表示可执行或来源已认证。

未解除的来源条件见 [deferred_source_issues.md](data.md#source-issues)；分数阶数据仍只提供响应回归与整数阶 PDE 诊断。后续先基于预检选择有资格的组合做原生短预算拟合，再安排新身份的正式实验。

## A3/A4 参数方程与二维对流扩散（2026-10-16）

本地 `domain-v5` 新增三个可执行 PDE 注册名；服务器已冻结矩阵不扩充。

| 注册名 | 原始布局与坐标 | 参考方程与来源边界 |
| --- | --- | --- |
| `parametric_burgers` | `u[t,x]` 为 200×251；`x=0.004*arange(251)`，`t=0.005*arange(200)` | `u_t=-u*u_x+0.02*exp(t)*u_xx`；初值 `(1.5-x)*sin(2*pi*x)`，两端零 Dirichlet。形状、初边值及数值残差与文献一致，尚未认证上游文件字节身份 |
| `parametric_convection_diffusion` | `u[t,x]` 为 250×201；`x=0.04*arange(201)`，`t=0.02*arange(250)` | `u_t=-(1+0.25*sin(x))*u_x+u_xx`；初值 `(8-x)*sin(x)`，两端零 Dirichlet。与 PIC 官方 `variable-GWFE.npy` 逐字节一致 |
| `advection_diffusion` | `Expression1` 按 C 顺序还原为 51×51×61×4，通道为 `x,y,t,u`；`x,y∈[-5,5]`，步长 0.2；`t∈[3,9]`，步长 0.1 | 与 DeePyMoD 官方数据逐字节一致；最高二阶空间导数为方法配置。生成系数与边界尚未认证，不将拟合系数写为真值 |

两个 NPY 的时间轴不含右端点。依据：[Adaptive DLGA-PDE，III.A.1–2](https://arxiv.org/pdf/2005.07916)；[PIC 数据，固定 revision](https://github.com/woshixuhao/PIC_code/blob/0230007c3457022b32b7f38b421ec0f9c817cd5d/data/Parametric_convection_diffusion/variable-GWFE.npy)；[DeePyMoD notebook，固定 revision](https://github.com/PhIMaL/DeePyMoD/blob/543c2e5fc7a6a5637be660775873724d884790ba/examples/PDE_2D_Advection-Diffusion.ipynb)。
SHA256、证据链接与未决项保存在 `_advanced.py`、`_core_sources.py`、`_provenance.py` 和资产清单中；加载时检查已核对文件的 SHA256，避免将既定坐标赋给其他观测。

```python
from kd.dataset import load_dataset

data = load_dataset("parametric_burgers")  # usol[channel,x,t]
data2d = load_dataset("advection_diffusion")  # usol[channel,x,y,t]
```

`configs/benchmark/parametric_advection.json` 对三项统一使用 `pdefind_nd`，候选系数基固定为 `x,t,sin(x),cos(x),exp(t)`，没有逐数据集方法覆盖。这是显式声明候选函数族的有限库诊断，不代表无需先验的系数函数发现。默认 baseline 的空坐标基保持原样；两个参数数据在未配置对应坐标基时返回 `method_unsupported`，旧 PDE 适配器也不实现其变系数发现。二维观测通过 `pdefind_nd`；旧一维适配器拒绝其空间维度，PDE-Net 所需周期边界没有来源依据。

训练与测试按时间块留出，先切分再求导，中间留两帧支撑间隔；时间系数使用原始绝对 `t`，测试段不重置时间。观测导数命名空间只含实际坐标、场和导数，参考方程不参与候选库构造或拟合，只用于独立数值诊断。三项均不声明认证结构恢复或前向 rollout，物理单位仍未知。2026-10-16 的短拟合中三项均报告候选库近零空间歧义 `ambiguous`，未按这些结果调整候选基或阈值。回归测试为 `tests/test_parametric_advection.py`。

同一协议下另注册 burgers2d、wave、klein_gordon、implicit_mixed；KG 副本不重复计权。
3 份稳态资产注册 steady_pde，经 SteadyPDEDataset 提供空间观测。Smile/EITech 的明确缺失标记按作者掩码处理。
逐文件哈希见 asset_manifest.json；坐标、几何与 source_blocked 条件见 deferred_source_issues.md。原 `results/validation/source_evidence.json.gz` 历史诊断已于 2026-10-20 随 `results/validation/` 删除。

## A5/A6 assets and API

See the [asset manifest](../results/dataset_audit_20261024/asset_manifest.json) and [source conditions](data.md#source-issues).
Green: 23 operator instances / 6 families; CSV: 25 candidates; pyqg: one two-layer system, run0 train / run1 test.
Optional xarray imports only in the pyqg loader. Unknown source, unknown license and missing asset are separate states.

The 18 names below were listed in `__all__` without bindings, so star import failed. They were removed from the public exports (2026-09-30) and not replaced with unproven look-alike data; select `load_dataset(name)` explicitly and check the source. Bound loaders and the unified entry point remain; `GreenOperatorDataset`, `ClosureDataset` and `FileRegressionDataset` were added.

| 移除名 | 迁移检查 |
| --- | --- |
| Burgers_equation_shock | burgers / burgers_sine：核验初边值和 shock 语义 |
| KdV_equation | kdv：核验历史文件身份 |
| KdV_equation_sine | kdv：sine 初值身份未证明 |
| Chaffee_Infante_equation | chafee-infante：旧名称文件身份未证明 |
| KG_equation | klein_gordon：二阶时间目标，核验旧源 |
| Allen_Cahn_equation | allen_cahn：核验来源版本 |
| Wave_equation | wave：二阶时间目标，核验旧源 |
| KS_equation | KS：确认原数据身份后选择 |
| Beam_equation | beam：来源阶数阻塞 |
| Heat_equation | heat：扩散系数真值未知 |
| Heat_equation_sin | heat：sin 初值身份未证明 |
| Convection_diffusion_equation_solution | convection_diffusion：solution 版本身份未证明 |
| Convection_diffusion_equation_simulation | convection_diffusion：simulation 版本身份未证明 |
| Diffusion_equation | 无证明等价的 canonical，不能替换成 Heat |
| Parametric_convection_diffusion | `load_dataset('parametric_convection_diffusion')`；已接入，需显式变系数候选基，见[上节](#a3a4-参数方程与二维对流扩散2026-10-16) |
| Parametric_Burgers_equation | `load_dataset('parametric_burgers')`；已接入，需时间系数候选基；上游字节身份仍未认证 |
| Parametric_wave_equation | parametric_wave：核验系数基版本 |
| Burgers_2D | burgers2d：核验旧文件身份和轴顺序 |

Package / star import performs no external observation I/O, model loading or xarray import; see [the test](../tests/test_green_closure_protocols.py).


<a id="fde"></a>

## FDE 数据、响应和整数阶诊断

2026-10-08 从用户提供的 FDE.zip 提取；2026-10-27整理到 `kd/dataset/data/fde/`。
压缩包中的 `dataset/` 外层目录已去除，文件名和文件内容保持原样：

```text
kd/dataset/data/fde/
  FDE.zip
  *.mat, *.dat                  # 7 个 MAT、3 个 DAT
  reference/fade_plot_3d.py      # 原始参考脚本
  extraction_manifest.json      # 原提取记录，字节不变，仍含历史路径
```

原压缩包保留。`data/fde/` 按项目外部数据约定排除在 Git 外。
原提取记录中的旧路径通过迁移清单映射，不回写历史提取证据。
压缩包 SHA256 为
`cce3cd979a009b50bcfcf075af261c634104a96cd0026f14ad4e312475420bc5`。
11 个提取文件均与压缩包成员逐字节一致；10 个数据文件的数值均可读取且全部有限。

### 文件与数组结构

下表的文件路径相对于 `kd/dataset/data/fde/`。MAT 字段保留原始轴顺序；
DAT 是无表头、空白分隔的数值矩阵。

| 文件 | 数据字段 / 形状 | 坐标与解释 |
| --- | --- | --- |
| `burgers.mat` | `usol (256, 201)`；轴为 `(x, t)` | 内置 `x (1, 256)`、`t (1, 201)`；与已有 Burgers 数据完全相同 |
| `Convection_diffusion.dat` | 矩阵 `(150, 120)` | 未内置坐标，当前无法确认轴顺序、步长或分数阶阶数 |
| `creep.mat` | `ex (56, 1)`、`t (56, 1)` | 56 个观测；时间严格递增且不等间隔，`ex` 的物理含义与单位未附说明 |
| `Ground_water_flow.dat` | 矩阵 `(100, 101)` | 未内置坐标，当前无法确认轴顺序、步长或分数阶阶数 |
| `KdV.mat` | `uu (512, 201)`；轴为 `(x, t)` | 内置 `x (1, 512)`、`tt (1, 201)`；与已有 KdV 数据完全相同 |
| `pt_fade.mat` | `un (15, 100)`；轴为 `(t, x)` | `t_det = 1, …, 15`；`x_lin = 0.15, 0.45, …, 29.85` |
| `pt_fde.mat` | `un (15, 100)`；轴为 `(t, x)` | `t_det = 1, …, 15`；`x_lin = 0.075, 0.225, …, 14.925` |
| `silt.mat` | `ex (43, 1)`、`t (43, 1)` | 43 个观测；不等间隔，前两行时间相同、观测不同，保留两行 |
| `tsfade_fft.dat` | 矩阵 `(150, 120)`；轴为 `(t, x)` | 与同名 MAT 的 `Exact` 对应，仅文本精度不同 |
| `tsfade_fft.mat` | `Exact (150, 120)`；轴为 `(t, x)` | 内置 `t (1, 150)`、`x (1, 120)`；坐标包含右端点 |

### 同源数据与坐标差异

`burgers.mat` 与 `kd/dataset/data/burgers.mat`、`Burgers_equation.mat`，以及
`kd/dataset/data/eqgpt/Burgers_equation/burgers_sine.mat` 逐字节相同。
`KdV.mat` 与 `kd/dataset/data/Kdv.mat`、`KdV_equation.mat`，以及
`kd/dataset/data/eqgpt/KdV_equation/KdV-PINN.mat` 逐字节相同。
这些文件保留在来源包的整理目录中，后续库存统计沿用既有实例身份。

`tsfade_fft.dat` 与 `tsfade_fft.mat` 的 `Exact` 最大绝对差为
`4.9996997208978655e-08`，对应同一份场观测的两种存储格式。
MAT 内置坐标与参考脚本初次读取原始数据时采用的坐标存在差异：

| 坐标 | MAT 内置值 | 参考脚本读取 DAT 时的设置 |
| --- | --- | --- |
| `x`，120 点 | 0 至 30，步长 `30/119 ≈ 0.25210084` | 0 至 29.75，步长 0.25 |
| `t`，150 点 | 0 至 15，步长 `15/149 ≈ 0.10067114` | 0 至 14.9，步长 0.1 |

读取 MAT 时应保留文件内置坐标；读取 DAT 时可以依据两格式的对应关系显式采用
MAT 坐标，并披露上述冲突。两者都保留，当前没有重采样、修正坐标或生成导数。
其他 DAT 文件的坐标仍待确认，不能直接套用这一网格。

`silt.mat` 的前两行均为 `t = 0.02447`，对应 `ex = 0.91021` 和 `1.15183`。
原始行顺序和两条观测保留，后续时间导数或分数阶算子计算需要先明确处理规则。

### 参考代码与接入状态

`reference/fade_plot_3d.py` 展示了读取 `tsfade_fft.dat`、加入相对均匀噪声、
构建神经网络和计算 Caputo 型分数阶导数所用积分的代码。
脚本设置 `noise_level = 25`、`alpha = 0.99`、`beta = 1.5`、积分点数 `n = 5`；
这些是脚本配置，压缩包没有证据确认它们就是各数据文件的生成参数。
噪声在脚本读取数据后添加，本次提取未加噪声。

脚本依赖未随包提供的 `STRidge` 模块和
`model_save/draft-2000-25/draft-20000.pkl` 权重，当前仅保留作参考，未执行。
包中未提供来源论文、仓库版本、数据许可、单位及完整参考方程。

### Benchmark 响应拟合接口

已通过 `kd.dataset.load_dataset()` 接入 7 个 `fde_*` 条目，数值调度为 `sr`，
科学任务为 `fractional_equation_response`，协议为 `fde-response-v1` / 指标 2.3。
用户选择当前评估观测响应拟合；分数阶算子、阶数及方程发现参考仍待补充来源。

| 注册名 | 预测目标 | 当前可用性 |
| --- | --- | --- |
| `fde_creep` | `ex=f(t)` | 可直接运行 |
| `fde_silt` | `ex=f(t)` | 可直接运行，重复时间对应的两行保留 |
| `fde_pt_fade` | `u=f(x,t)` | 可直接运行，保留 MAT 内置坐标 |
| `fde_pt_fde` | `u=f(x,t)` | 可直接运行，保留 MAT 内置坐标 |
| `fde_tsfade_fft` | `u=f(x,t)` | 可直接运行，采用 MAT 而非绘图脚本网格 |
| `fde_convection_diffusion` | `u=f(x,t)` | 需提供坐标及其来源，缺省记录 `source_blocked` |
| `fde_ground_water_flow` | `u=f(x,t)` | 需提供坐标及其来源，缺省记录 `source_blocked` |

加载示例：

```python
from kd.dataset import load_dataset

dataset = load_dataset("fde_tsfade_fft")
print(dataset.X.shape, dataset.y.shape)  # (18000, 2), (18000,)
print(dataset.variable_names)           # ["x", "t"]
train, test, metadata = dataset.temporal_holdout(test_size=0.2)
```

两个无坐标 DAT 的加载选项为 `coordinates={"x": ..., "t": ..., "layout": "tx",
"evidence": "坐标来源说明"}`；`layout` 可显式设为 `xt`。
向量必须与原矩阵匹配、有限且严格递增；通过配置时放在
`overrides.datasets.<注册名>.coordinates`。已有 MAT 的内置坐标不可覆盖。

#### 划分与评分

按排序后的唯一时间值划分，训练使用最早的 `floor(n_times * (1-test_size))`
个时间，测试使用余下的较晚时间；两侧各保留至少一个时间值。同一时刻的全部空间点
和重复观测放在同一侧。划分仅依赖坐标，不依赖响应值或随机种子。
`max_train_samples` 只在训练块内按 seed 无放回采样；完整测试块保留。
这是同一记录内的时间外推评估，不提供跨记录独立泛化结论。

输入、目标均保留原始数值，不添加噪声、不估计导数、不进行拟合式归一化。
复用 SR 的 MSE、RMSE、R²、有限预测覆盖率；`test_nrmse` 的分母是测试响应标准差。
没有参考公式，`ground_truth` 为 null，所有结构恢复指标不适用，
`recovery_eligible=false`。结果包含 `metric_target=observed_response` 与
`fde_response_protocol_version`，并按科学任务及指标版本分组。

缺失原始文件记录 `error / missing_asset`，缺少 DAT 坐标记录
`skipped / source_blocked`；两者都保留已声明的 `u` 或 `ex` 目标及分母。
无效数值、缺失 MAT 字段及坐标/形状错误直接报错，不自动修补。

#### 配置与运行

[独立配置](../configs/benchmark/fde_response.json) 选择 5 个可直接运行的记录和全部
10 个 SR 适配器，共 50 个单 seed 标量拟合。配置使用 smoke 参数，每目标拟合上限
90 秒；模型依赖与外部权重的可用性沿用各适配器的检查。

```bash
## 生成清单，不拟合
python run_benchmark.py --config configs/benchmark/fde_response.json --dry-run

## 使用 gplearn 检查数据与接口
python run_benchmark.py --config configs/benchmark/fde_response.json --models gplearn --check-compatibility --output-dir results/fde_response_check

## 对五个记录做有界 smoke 拟合
python run_benchmark.py --config configs/benchmark/fde_response.json --models gplearn --output-dir results/fde_response_smoke
```

FDE 条目为 opt-in，默认 `datasets=["*"]` 的既有矩阵不扩展。
显式选择 `--tasks sr --datasets "fde_*"` 可审计全部 7 个响应注册名，包括两个坐标待补齐的条目。
Burgers、KdV 和 tsfade 文本副本只进入重复资产清单，不产生独立拟合。
本次接入位于开发树，服务器当前冻结实验使用原源码、原配置和原分母。

相关回归 281 项通过；gplearn 对五个可用记录的真实 smoke 全部正常返回。
测试范围、误差解释与证据路径见 [验收记录](validation.md#fde-响应拟合接入2026-10-08)。

### 全部 PDE 方法覆盖

按用户补充要求，为 5 个时空场增加后缀 `_pde` 的网格接口。其中
`fde_pt_fade_pde`、`fde_pt_fde_pde`、`fde_tsfade_fft_pde` 可直接运行；
`fde_convection_diffusion_pde`、`fde_ground_water_flow_pde` 仍需显式坐标及其来源。
这些接口使用响应拟合中的同一份观测和物理家族身份，原始 `(t,x)` 数据只转置为
PDE 接口的 `(x,t)`，不插值、不增加空间轴。`creep`、`silt` 只有时间曲线，继续用于响应拟合。

[PDE 配置](../configs/benchmark/fde_pde.json) 选择 3 个可用场与全部 13 个 PDE 方法，
单 seed 共 39 cases。方法包括 `pdefind_nd`、`implicit_pde`、`dscv`、`spr`、`sga`、
`dlga`、`deepmod`、`pdefind`、`pdenet`、`weakform`、`eqgpt`、`sindy`、`pysindy`。
实际兼容性检查为 36 compatible、3 incompatible：现有 PDE-Net 适配器要求二维空间，
这 3 个场只有一维空间，其目标保留为 `skipped / method_unsupported`。

当前科学任务标记为 `fractional_field_integer_pde_diagnostic`，协议
`fde-pde-diagnostic-v1`。现有方法拟合整数阶演化 RHS；`implicit_pde` 在同一组
整数阶导数上搜索隐式关系，保留单位范数归一化和歧义诊断，隐式关系不保证能解为演化 RHS。
评分目标为 `observed_equation_residual`，`fractional_operator_evaluated=false`。
分数阶算子、阶数和参考方程尚未认证，结构恢复均不适用。

所有 PDE 方法使用相同划分：最后 `max(3, ceil(n_t * test_size))` 帧为测试块，
前面紧邻的两帧隔离，其余较早帧训练，训练至少需要 5 帧。
15 帧的两份记录在默认 20% 留出时采用 10 帧训练、2 帧隔离、3 帧测试。
先划分观测，再在各块内部估计导数，不共享初始帧，也不从测试数据选择候选方程。
无验证边界条件，场预测与 rollout 为 `abstain`。

FDE 的传统 PDE 残差评分覆盖完整测试块，包括首帧；支持观测坐标 `x` / `x1`、`t`
出现在 RHS 中。SGA 在拟合预算内导出原生 STRidge 系数、默认候选项及生成树的空间导数，
原始树形展示文本另外保留，避免把无系数的展示文本当作最终方程。
共同评分采用严格符号运算；含除零等非有限候选保留 `nonfinite_candidate` 和零覆盖率，
不授予误差分数。无法导出或解析的候选保留相应 `equation_residual_status`。

评分沿用各 PDE 适配器的既有协议：传统方法为 2.1，`pdefind_nd` / `implicit_pde`
为 2.2，分别保留其残差归一化定义与有限覆盖率。报告按科学任务、指标版本分组，
不能把残差分数与响应拟合 RMSE 混合排名。两份接口也不作为新增独立数据记录计权。

[合并配置](../configs/benchmark/fde_all_methods.json) 包含 50 个响应拟合 cases
和 39 个 PDE cases，共 89 cases，使用 smoke 参数、每目标拟合上限 90 秒。
使用方式：

```bash
## 审计响应与全部 PDE 方法的组合
python run_benchmark.py --config configs/benchmark/fde_all_methods.json --dry-run

## 检查全部 PDE 方法的原生入口与数据适用性
python run_benchmark.py --config configs/benchmark/fde_pde.json --check-compatibility

## 有界执行 PDE 诊断
python run_benchmark.py --config configs/benchmark/fde_pde.json
```

两个新增配置与原响应配置均为 opt-in，默认矩阵和服务器冻结实验沿用原范围。

最终相关回归 362 项通过。39 组合的原生入口短预算 smoke 为 33 正常返回、
3 PDE-Net 不适用、3 EqGPT 超时；评分修订后的 DSCV / SGA / PDE-FIND 共 9 cases
全部返回，其中 8 个残差有限、1 个 SGA 候选非有限。EqGPT 单独使用默认 90 秒拟合预算
仍在本地 CPU 超时，不能将其称为已完成有效拟合。证据与边界见
[PDE 验收记录](validation.md#fde-全部-pde-方法覆盖2026-10-08)。

<a id="source-issues"></a>

## 未解决的来源条件

更新：2026-10-16。用户指示先记录、后续解决。下列问题不自动解除。

两个参数 NPY 与二维 `Advection_diffusion.mat` 已经核对坐标并接入，见[新增接入记录](data.md#a3a4-参数方程与二维对流扩散2026-10-16)。Burgers 尚缺字节一致上游文件；二维对流扩散尚缺生成系数与边界，均保留未认证状态。

| 范围 | 未决问题 | 当前处理 |
| --- | --- | --- |
| A1 CYT | 单位、缩放、特征导出及几何身份 | 拒绝未验证泄漏特征；不声明跨几何 OOD |
| A1 固体／橡胶 | 应力／温度单位、跨研究材料身份、compound 编码 | 使用源研究／曲线身份，不声明跨材料泛化 |
| A1 VGS／WaveBreaking | 仿真/实验尺度、几何/边界、记录独立性与投影误差基准 | 保留局部窗口/帧划分，不认证跨系统 OOD |
| A2 Heat／compound | Heat 系数真值；compound 源符号冲突 | 不计认证恢复，不调阈值放行 |
| A3 WDwake | 物理坐标与边界 | source_blocked |
| A3 Beam | Beam 阶数／系数 | source_blocked |
| A4 Smile／EITech | 已追回字节一致的作者代码/资产，明确Indeterminate掩码；连续物理边界仍未知 | source-masked-cartesian-v1本地接入并验证离散导数支持，待远端原生；不插值、不删数值零 |
| A5 periodic／jump | 原 MAT 无 ExactGreen；plot_Green.py 发现结果不是参考真值 | 留出响应拟合可运行；参考核评分 abstain |
| A5 两份 data2 同名 MAT | negative_helmholtz、periodic_helmholtz 字节不同，来源未知 | 不注册、不覆盖、不增加家族分母 |
| A5 Green 来源 | U_hom 边界生成记录、单位、噪声尺度、forcing 物理身份 | 固定供应 U_hom；家族列序共享划分，存 F 哈希；不认证物理等价 |
| A6 pyqg | 生成器版本、精确 filter cutoff、在线稳定性 | 按 NetCDF stored forcing 符号做离线闭合；在线未评估 |
| A6 外部资产 | 数据许可证／可再分发依据 | manifest 记录 unknown；不用代码许可替代数据许可 |
| A6 预训练 | E2E 原语料；SymbolicGPT 精确结构交集；EqGPT 系数／观测重叠 | 分开记录结构暴露与观测重叠；不下载权重 |

证据：[资产清单](../results/dataset_audit_20261024/asset_manifest.json) 与 [验收摘要](validation.md)；原逐文件历史诊断 results/validation/source_evidence.json.gz 已于 2026-10-20 随 results/validation/ 删除。
