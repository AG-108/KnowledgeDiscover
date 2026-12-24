# Benchmark metric protocol

## 当前评分版本

新建主轨任务默认使用 `4.1`。冻结清单中显式声明的 `4.0` 仍调用
`expression-fast-v4`。下文的 2.x 记录对应早期协议或独立轨。

- `expression-fast-v4.1` 按输入列顺序识别从 1 开始的 `x1`、`x2` 等变量名，已声明的列名优先。
  支持 `ln`、`square`、`power`、`maximum`、`minimum` 和反三角函数的常用拼写。
  表达式复杂度上限、数值探针与阈值保持不变。结构匹配忽略系数，不能证明数值等价。
- 新建 ODE 任务默认用 `ode-rollout-v2` 解析上述写法，并在右端返回复数时拒绝积分。
  历史对照可显式指定 `evaluation.ode_rollout.protocol = "ode-rollout-v1"`。
  表达式评分版本和积分版本分别记录，复评时对同一组所有方法采用相同版本，保留原始失败分母。

## 数据与历史协议

当前工程验收见 [验收摘要](validation.md)，来源条件见 [待解决问题](data.md#source-issues)。本地开发树数据协议 `domain-v5`；服务器冻结实验仍为 `domain-v4`，两者不混用。新增轨指标 2.3；本地修复范围见[数据接入修复](data.md#domain-v5-接入修复2026-10-11)。

Raw per-target records are written to `benchmark_summary.json/csv`; method/task aggregates
are written to `benchmark_aggregate.json/csv`. Original adapter records declare
`metric_protocol_version = "2.1"`. Older records remain readable, but failed legacy rows
cannot be retroactively classified as recovery-eligible when that fact was not stored.
Aggregates are partitioned by metric, execution (`target-v2` for current runs;
legacy `target-v1` remains readable) and dataset (`domain-v5` locally,
`domain-v4` for the frozen server experiment) protocol versions, and by `scientific_task` within each method.
Paired and seed-family reports also isolate dataset versions. CYT closure and
material constitutive targets are separate physical tasks even though both use
the numerical `sr` adapter. `n_cases`, `n_target_rows`, and `denominator_unit = target_row` make clear that a
multi-target ODE contributes several target rows but only one configured case.
The same applies to source material/curve instances expanded from one solid
dataset name. Target-weighted means are not family-balanced statistics; the
planned E3 analysis must account for related materials and repeated variants.

## Recovery and denominators

The protocol separately reports run success (`status` and `success_rate`), evaluator/parse
coverage (`*_parse_coverage`), and recovery. `*_conditional_rate` is conditional on a
parsed valid output. `*_lower_bound` treats all other eligible rows as zero. The principal
`*_recovery_rate` uses every eligible row but is emitted only when every valid algorithm
output was evaluated, so evaluator bugs do not silently become algorithm failures.
`recovery_eligible` is predeclared for cases with trusted ground truth. The unconditional
denominator contains every eligible row, including `error` and `timeout`; skipped tasks
and rows without trusted truth are excluded. Evaluator coverage remains visible so an
evaluator failure is not silently described as an algorithm failure.

For SR/ODE, protocol 2.1 `exact_recovery` means structural recovery: after variable
normalization and additive expansion, discovered and reference expressions must have the
same additive terms, but numeric coefficients are ignored. Numeric exponents remain part
of the structure, so `x**2` and `x**3` do not match. Numeric scale or offset inside a
function argument is treated as a coefficient rather than a structural operator.
`structural_recovery` is an explicit alias, and
`exact_recovery_semantics = additive_term_structure_ignoring_numeric_coefficients` is
stored with every row. `exact_recovery_rate` uses the eligible denominator.

`coefficient_error` is reported separately, and only after structural recovery. It is the
relative L2 error between coefficients aligned by the recovered structural terms, with an
absolute L2 fallback when the reference coefficient norm is zero. Protocol 2.1 retains the
old strict SymPy equality as `algebraic_exact_recovery`; protocol 2.0 `exact_recovery`
records should therefore be interpreted as the legacy strict algebraic diagnostic, not
pooled with protocol 2.1 structural recovery.

The local implementation as of 2026-10-25 independently versions SR/ODE
coefficient error as `coefficient_error_metric_version="2.0"`. It first retains
the original strict structural test (`structural_recovery_metric_version="1.0"`),
then makes each polynomial denominator base of a negative integer power monic,
using lexical symbol order and compensating its numeric scale outside the power.
This removes arbitrary common numerator/denominator sign and scaling before
coefficient alignment. It does not cancel factors, combine fractions, delete tiny
terms, normalize nonpolynomial denominators, or certify expression domains.
The normalization is a declared parameter convention, not a unit-invariant
physical distance. The relative L2 formula and structural eligibility are unchanged.

`expression_metrics(..., coefficient_metric_version="1.0")` retains the legacy
comparison. Method/task aggregates separate coefficient v2, v1, and unlabelled
`legacy/unknown` records. Historical scores and frozen sources are not rewritten.
Any additional coefficient analysis must use one declared version; the default
paired/seed-family reports do not include coefficient error. The v2 analytic counterexamples and 107 server Python3.10 integration tests passed
on 25 October in a separate snapshot; see [the evidence and limits](benchmark_preparation.md#scoring).
PDE coefficient scoring is unchanged by this SR/ODE sub-version.

For PDE, `pde_support_recovery` means equality of nonzero additive term-support sets; it
deliberately ignores coefficient error. `term_support_accuracy`, precision, and recall give
Jaccard and directional scores. `coefficient_error` separately gives aligned relative L2
coefficient error when numeric ground-truth coefficients are available.
`coefficient_recovery` additionally requires aligned coefficients to satisfy
`rtol=0.05, atol=1e-8`; the tolerances are stored in each result.

The old `exact_symbolic_recovery` field remains as an explicitly labelled legacy alias of
`pde_support_recovery`; it is not exact coefficient-aware symbolic recovery. New records
also contain `exact_symbolic_recovery_semantics` and
`pde_support_metric_version = "2.0"`. Aggregates expose new `pde_support_*` names while
retaining the old aggregate rate as the same compatibility alias.

## Prediction errors

SR/ODE `test_nrmse` is RMSE divided by target standard deviation; `test_r2` is
`1 - MSE / variance`. ODE splits hold out complete trajectories. Prediction records expose
total points, finite points, and finite coverage; errors are withheld unless coverage is one.

PDE residual metrics compare finite-difference `u_t` with the discovered RHS on a fixed
held-out domain:

- `equation_residual_total_points`: all declared residual points;
- `equation_residual_points`: points where target and prediction are finite;
- `equation_residual_finite_coverage`: their ratio.

MSE/NRMSE are reported only when coverage is 1. A candidate with NaN/Inf predictions
cannot obtain a deceptively good score by dropping invalid-domain points. Aggregates report
mean finite coverage separately. Rollout remains a separate metric family.

Native model prediction and equation rollout are distinct estimands and retain separate
fields. Validated equation rollout currently supports only scalar, uniform 1-D periodic
grids whose periodic endpoint is excluded. Metadata must declare `periodic` boundaries,
`periodic_endpoint_excluded`, `spectral_fft`, the SciPy solver and tolerances, and a
reference NRMSE tolerance. The ground-truth equation is rolled out and checked against the
reference trajectory before any candidate is scored. Missing metadata, unsupported grids,
or failed reference validation produce an explicit abstention status. Older raw rollout
fields are legacy diagnostics and are not aggregated as validated equation rollout.

## Information criteria and statistical reporting

### Automatic training AIC/BIC/AICc (`training-gaussian-ic-v1`, added 2026-11-17)

Computed by default for every `ok` SR/ODE/PDE row with an expression
(`run_benchmark._apply_training_information_criteria`); disable with
`evaluation.information_criteria = {"enabled": false}`. Auxiliary: evaluator
failures never change the row status. Implementation:
`kd/evaluation/information_criteria.py::expression_training_ic`.

- **Observations.** SR/ODE: the shared `X_train/y_train` produced by
  `regression_problems` (ODE target = shared finite-difference state derivative).
  PDE: every frame of the shared `temporal_block_holdout` training view, target =
  `np.gradient` finite-difference `u_t`, terms from the same FD namespace as
  `pde_equation_residual`. `pdefind_nd` is scored on this common view, not on its own
  gap-split view, so all methods of one dataset share identical observations.
- **Likelihood.** i.i.d. Gaussian, variance profiled out:
  `AIC = n ln(RSS/n) + n(ln 2π + 1) + 2k`, `BIC = ... + k ln n`,
  `AICc = AIC + 2k(k+1)/(n-k-1)`, with `k = k_structural + 1` (variance).
  This is the textbook least-squares form; the additive constant cancels in
  within-instance differences.
- **Free parameters (`numeric-constant-nodes-v1`).** Each numeric node of the
  canonical SymPy form (after automatic constant folding and merging of identical
  additive terms) except integers, rationals with denominator <= 12 and
  integer-valued float exponents. Not a token count; structure search is not
  penalized.
- **Estimation.** Constants are re-optimized by `scipy.optimize.least_squares`
  starting from the submitted values; `aic/bic/aicc` use the better (lower RSS)
  of submitted/refit, i.e. a local MLE conditional on the structure.
  `aic_submitted/bic_submitted/aicc_submitted` keep the as-exported score.
  Complex-valued predictions are non-finite, never truncated to their real part.
- **Interpretation limits.** Compare only rows with the same dataset/instance/
  target/seed (ΔAIC, ranks). With n in the thousands to 10^5 and noise-free data,
  the penalty is a negligible share of the score, so the criteria mostly rank
  training residual; on PDE derivative targets an over-complete term set can beat
  the true structure (see `results/analysis/ic_posthoc_20261117`). Exported
  expressions can differ from the model's own predictor (e.g. gplearn protected
  operators); the post-hoc script records this as a fidelity check.
- SGA's native selection score (`2*AIC_ratio*k + 2 ln MSE`, no `n`) is exported as
  `sga_native_aic`, never as `aic`.

Post-hoc scoring of finished runs without refitting baselines:
`scripts/score_information_criteria_posthoc.py` (reads each terminal row and its
frozen case configuration from `record.json` or the legacy `case.json`, rebuilds
the same split, verifies `n_train/n_test` and the
recomputed held-out error, writes a separate artifact).

### Legacy explicit-provenance mode

AIC/BIC are opt-in through dataset evaluation metadata and require a known free-parameter
count plus a supplied log-likelihood or an explicitly declared Gaussian RSS likelihood.
The runner additionally requires `likelihood_data_role=training`,
`parameter_estimation=maximum_likelihood`, the actual `n_observations` and either
`log_likelihood` or `residual_sum_squares` in the opt-in evaluator configuration.
It never substitutes held-out MSE for maximized training likelihood. Without these
inputs it abstains. These declarations are a provenance contract, not a certificate
that an arbitrary baseline really computes a maximum-likelihood estimate.
For `gaussian_mle_variance`, the estimated variance adds one free parameter and is recorded
separately. Syntax tokens are never treated as free parameters, and raw criteria are not
averaged across unrelated datasets.

Paired comparisons include dataset, instance, target, seed, metric/execution protocol, profile, and regime;
duplicates are rejected rather than overwritten. Reports expose paired and per-model
evaluable counts. Family uncertainty is grouped by method/family/metric-and-execution-protocol/profile/regime,
first averages available targets within a seed, then reports variability across seeds.
These are explicitly labelled available-case means, not unbiased estimates under missingness.
Each instance/target runs in its own worker. A timeout produces only that target's
terminal row; subsequent targets still run. Resume includes terminal failures and
recovers worker commits missed by an interrupted parent. Preparation failures preserve
known ODE target and generated-instance counts; an unknowable remainder is explicitly
marked `target_manifest_complete=false` and counted as `n_incomplete_target_manifests`.
Such cases require resolution before interpreting a formal experiment's denominator.

The shared rollout metadata's solver block must explicitly contain `method`,
`rtol`, `atol` and `max_step` (`null` explicitly permits adaptive steps without an
additional maximum). Settings, endpoint convention and reference tolerance are
saved with each scored rollout. PDE residual errors still use estimated derivatives;
rollout and residual are different diagnostics and should not be conflated.

## Resource and status fields

Each row records wall-clock runtime, peak CPU RSS, optional CUDA allocator peak, and one of
`ok`, `timeout`, `error`, or `skipped`. Success and timeout rates use all rows. Missing
values serialize as JSON `null`, never non-standard NaN.

Fields inherited from `target-v1` include `target_id`, attempt number, execution policy,
`setup_seconds`, `fit_seconds`, `score_seconds`, and `worker_elapsed_seconds`.
The legacy `runtime` measures the target adapter including scoring; killed workers use
elapsed worker time. Use `fit_seconds` when comparing the fit budget. Preparation is
separately supervised, and fit is hard-limited to T + grace. Scoring has its own cap.
`timeout_phase` distinguishes setup, fit and score failures; a score timeout is never a
successful recovery. C5/C6 resource accounting is described below; C7 method parallelism
is implemented. `target-v2` also implements cooperative soft stopping at the fit deadline;
native blocking work remains protected by the T + grace hard limit.

Every new row has one of seven `stop_reason` values: `budget_exhausted`, `time_limit`,
`converged`, `early_stop`, `hard_timeout`, `error`, `resource_limit`. Explicit adapter `stop_reason_`
signals take priority: SINDy records support convergence, DSO and LLM-SR record their
early-stopping conditions, and gplearn's shortened generation history records early stop.
Where the backend exposes no reason, a normal return uses `budget_exhausted` with
`stop_reason_source=native_return`; this is a fallback classification, not evidence that
every native budget unit was consumed. Other sources are `adapter`, `generation_count`
and `runner`. Failed/skipped rows use `error`, RSS-limit failures use `resource_limit`,
and hard timeouts use `hard_timeout`;
the separate status retains the failure/skip distinction. `target-v2` records soft
`time_limit` signals from the cooperative fit deadline. Aggregates include reason counts/rates and source counts. Legacy rows
without a reason remain `unknown` in these distributions; their files are not rewritten.

## C5/C6 resource protocol slots-v1

The parent supervisor samples each worker process tree, including interpreter startup,
setup, fit and target scoring, and retains costs when a worker errors or is killed.
`cpu_seconds` sums user + system CPU seconds per observed PID/create-time; it is a
sampled estimate, not wall time. CPU totals retain exited children's last measurement
and exclude parent-reported children CPU to avoid double counting. Short-lived children
and RSS spikes entirely between polls can be missed (slot default: 50 ms). A final
worker self CPU measurement supplements the sampler on normal completion. Missing
CPU measurements remain null; `resource_monitor_source` and measurement coverage are
reported rather than replacing missing values with zero.

`gpu_occupied_seconds` measures exclusive GPU-slot wall time through worker cleanup,
including setup and scoring. It measures reserved GPU capacity, not kernel execution
time or GPU utilization. CPU slots record zero. Unconstrained diagnostic CUDA runs use
device-assignment wall time and label `gpu_occupied_source=device_assignment_wall`;
exclusive slots label `exclusive_slot_wall`. These measurements are kept in distinct
resource cohorts. `peak_memory_mb` is sampled process-tree RSS (shared pages can be
counted per process); `peak_gpu_memory_mb` remains the optional worker CUDA allocator
peak, not whole-device VRAM or external vLLM allocator memory.

`resource_policy`, `resource_policy_hash`, `resource_slot` and the execution policy
record affinity, visible CUDA device, thread count, RSS ceiling, sampling interval and
declared service PIDs. `resource_limit=rss` maps to `status=error`,
`stop_reason=resource_limit`; it remains in the denominator and `n_resource_limit`.
Preparation failures that prevent enumerating actual targets keep the existing
incomplete-manifest marker; they cannot certify a frozen denominator.

C7 adds `parallelism_protocol=d2-parallel-v1` to new resource policies and records
the applied `thread_environment` in summary JSON/CSV. This changes the resource hash
and isolates the new per-task numerical thread limits from older C5 histories, whose
original policy and terminal rows remain readable. Slot manifests record the effective
method worker counts before execution and case hashing; search budgets are not changed
by this binding. See the [method card](methods.md#d2-method-parallelism-c7).

Summary JSON/CSV retain these fields. Aggregate JSON/CSV partition by resource policy
hash and contain `cpu_seconds_total/mean/measured_rows`,
`gpu_occupied_seconds_total/mean/measured_rows`, and `worker_elapsed_seconds_total`.
Shared case preparation and coupled ODE scoring are separate row fields
`preparation_cpu_seconds`, `preparation_gpu_occupied_seconds`,
`system_score_cpu_seconds`, `system_score_gpu_occupied_seconds`; their aggregate
`*_total` counts each case once, rather than once per RHS. Complete case cost is target
worker totals plus these shared totals. Repeated interrupted attempts remain in their
attempt histories and are not silently added to first-terminal-row costs.

Declared vLLM service trees contribute incremental CPU and simultaneous RSS alongside
the worker. GPU slot wall time already covers both, so it is not doubled for the
service. Frozen reports validate case resource policies and isolate resource cohorts;
seed-family and paired reports also isolate resource policy hashes.

## LLM evaluation scope

Any optional LLM judge is scoped only to physical credibility under declared physical
conditions and evidence provenance. It must not score scientific explanatory value,
novelty, familiarity, or conformity to a conventional equation form. Such a judge is not
part of the numeric recovery fields above and requires separate validation.

A1/A2 来源、资格、同源观测与协议迁移见 [验收记录](validation.md)；
旧 domain-v1 与新 domain-v3 结果不混用，来源不足尚未正式就绪。

## 方程残差协议 2.2

新方法使用 metric_protocol_version=2.2、equation_protocol_version=equation-v1。
规范化残差使用训练列 RMS 与系数单位范数；整体缩放/反号不改变评分。
固定训练尺度不依赖测试残差；保留全部观测分母及导数有限覆盖。
与旧 2.1 的 u_t NRMSE 分别聚合；steady_pde 独立汇总。
库秩、近零空间与 ambiguity 写入 details；未认证来源或多关系歧义不计唯一恢复。
没有 BVP/rollout 时 prediction_status=abstain，不报告虚假场预测或全零目标 R²。

## A5/A6 metric protocol 2.3

Green primary score: held-out whole-forcing response MSE and RMSE divided by training (U-U_hom) RMS. Per-forcing error, inverse rank/conditioning and coverage are recorded. Reference AST is scoring-only; reference-forward floor uses all-response RMS as a separate diagnostic. Fixed offdiagonal mask abs(x-xi)>1e-12 includes exclusion fraction; forward integration retains the diagonal. No certified kernel recovery.

For the 2026-10-23 development selection, test columns were reserved within each
split, but all 100 columns in each base dataset were used somewhere across the
three selection seeds. These retained test labels do not establish globally
unseen evaluation after multi-seed selection. Independent forcing validation
requires a separate justified observation source; see the
[144-job column audit](benchmark_preparation.md#scoring).

FDE responses use metric protocol 2.3 and `fde-response-v1`, numerical task `sr`,
scientific task `fractional_equation_response`. Targets are observed `u(x,t)` or
`ex(t)`; no integer or fractional derivatives are estimated. The latest unique
times form the test block; tied times and all spatial points in each frame stay
together. Training caps sample only the earlier block, with raw units retained.
Scores reuse SR MSE, RMSE, test-standard-deviation NRMSE, R² and finite prediction
coverage. Reference formulas and fractional orders are unknown, so recovery is
ineligible. Missing coordinates retain `source_blocked` targets; byte duplicates
and the rounded tsfade DAT alias add no independent fits. See [FDE](data.md#fde).

FDE PDE views use `fde-pde-diagnostic-v1` and the separate scientific task
`fractional_field_integer_pde_diagnostic`. All 13 PDE adapters are enumerated;
PDE-Net retains an unsupported status for scalar 1D fields. Integer derivative
residuals retain the adapters' metric protocols 2.1 or 2.2 and their respective
normalization definitions. All methods use disjoint temporal blocks with two
unused frames and at least three test frames; derivatives follow the split.
Implicit search uses the same observations with an implicit target representation.
No fractional operator is evaluated, recovery is ineligible, and rollout abstains
because boundary evidence is absent. These are views of existing observations;
response scores and residual scores belong to separate comparison groups.

pyqg scores physical s^-2 MSE/RMSE, held-out-run layer/frame NRMSE and finite coverage of declared sampled points. Training-only normalization, indices/weights are recorded; expressions use standardized inputs/output. Offline closure does not establish online stability. File SR keeps official pairs or fixed input-range interpolation holdout, with unknown truth. New tracks are recovery-ineligible until source certification.

## E1–E3 evaluation extensions

The original E1–E3 release retained derivative metric protocol 2.1. Its ODE trajectory
fields identify `ode-rollout-v1` and reference controls identify `reference-v1`. The scoring configuration
is part of case identity and the frozen report's protocol grouping.

ODE RHS are assembled in state-variable order only after all component fits finish.
The scoring view uses the same whole-trajectory split as derivative regression and
supplied static covariates. An initial observation starts each integration and is
excluded from error. NRMSE uses each held-out trajectory/state's standard deviation,
then averages trajectories equally. Constant-state normalization is an explicit
abstention. Candidate expression evaluation uses strict symbolic arithmetic, rather
than a baseline's protected numerical operators. Unknown symbols and unsupported
syntax are reported, without inventing parameters or substituting another RHS.

The declared reference must reproduce the observed trajectories within the frozen
tolerance before a candidate rollout is scored. Reference disagreement, incomplete
systems, unparsed/nonfinite RHS, divergence, solver failure and scoring limits retain
their statuses and target denominators. A failed trajectory gives no finite overall
trajectory score. This validation does not certify noisy Robertson derivatives or
online stability. Reference/test observations are never used for model fitting or
candidate selection. System scoring time is recorded separately from target fit time.

Reference rows use the shared observation scoring code without fitting coefficients.
Declared formula/generator/coefficient references can provide a numerical error floor;
unverified source references remain diagnostics. Missing or unsupported truth is an
explicit abstention. Reference recovery and ranking are ineligible.

`frozen-report-v2` validates manifest SHA256, row identity/timing and declared targets.
It isolates metric/data/execution protocols, task, profile, scoring settings and CPU/GPU.
Error means average targets within instance, instances within dataset, datasets within
family, families within seed, then seeds equally. Available-success means expose
evaluable target coverage. Recovery lower bounds retain eligible failed/unparsed rows
as zero. Bootstrap resamples whole seeds (2000 samples, 95% percentile interval,
deterministic manifest-derived RNG); fewer than two evaluable seeds have no CI.
Status counts and success denominators include missing terminal outputs. All source
metadata remain unchanged; input hashes accompany standalone PNG/PDF figures.


<a id="auxiliary"></a>

## 辅助评估原型及验证边界

Both evaluators are opt-in and not validated for ranking. The plan recommends
reporting them in an appendix or as future work.

### PDE PIC (PyTorch reference implementation, v4)

v4 (2026-11-17) changes only the accepted term grammar: any monomial in
`u, u_x, u_xx, u_xxx, x` with non-negative integer powers (total degree <= 6),
canonical names such as `u_x^2`, `u^2*u_x`, `u*u_x*x^2`; the historical ten names and
their order are unchanged. Division by fields, transcendental terms and non-finite
coefficients remain abstentions. The numerical PIC composition is unchanged; the
version bump invalidates v3 reference caches. On experiment 1 this raises parseable
PDE rows from 120/165 to 155/165.

Implements the Physics-informed Information Criterion of Xu et al. (2022) as
`PIC = r_loss * p_loss` (not the legacy additive parsimony score). Enabled only
through `evaluation.physics_informed_pic`; see `configs/benchmark/pic_runner_example.json`.

Protocol: `prepare_torch_pic_reference` trains one CPU ANN on the temporal training
block and evaluates it on a rectangular `(x,t)` grid derived only from training
coordinates. Each candidate starts from an exact clone with the same optimizer,
collocation grid, seed and epoch budget. Every PINN epoch computes `u_t`, `u_x`,
`u_xx` by autodiff, refits coefficients by homogeneous TLS, then takes one Adam step
on `MSE_observation + physics_weight * MSE_PDE`. The reference cache key is SHA-256
over version, config, training indices and data bytes; cached state is a safe NumPy
archive. Optional gates (`reference_max_normalized_rmse`,
`pinn_min_relative_loss_improvement`, `pinn_max_final_loss`) turn inadequate fits
into explicit failure statuses. Results record `original_coefficients` (submitted),
`reference_fit_coefficients`, `window_coefficients` and `refitted_coefficients`,
plus costs and ANN diagnostics. PIC failures never change the baseline's status.

Deviations from the official `PIC_PDE_discovery.py`
(<https://github.com/woshixuhao/PIC_code>, accessed 2026-09-21): only scalar 1D
`u_t = Theta c` with monomial terms (v3: `1, u, u_x, u_xx, u_xxx, u*u_x, u*u_xx,
u*u_xxx, u^2, u^3` only);
`tanh` or sine activations (no rational activation or equation-specific convergence
procedure); explicit TLS sign convention; windows follow the author's ten
half-range windows shifted by range/20 but sample one fixed grid; underdetermined
TLS systems and near-zero mean window coefficients are rejected.

Calibration status: the ranking validation (true structure versus missing/extra-term
candidates on multimode Burgers and KdV, three seeds, 6/6 true-structure top-1
threshold) recorded 1/6 to 4/6; the latest 5000-epoch sine run gave 3/6. **PIC does
not pass and must not determine rankings.** The validation and standalone smoke
scripts (`scripts/run_pic_ranking_validation.py`, `scripts/run_pic_torch_example.py`)
and their configs were removed on 2026-10-20 and remain in commit `718588b`; the
runner path above is the maintained entry point.

### Physical credibility (offline prototype)

Scope (user decision): assess consistency with observed evidence and declared
physical assumptions on a specified domain. Do not score explanatory value,
novelty, familiarity or narrative appeal. Passing checks does not prove an equation
is the governing law.

Each check has a stable identifier, property, source and version; whether it is
supplied, derived or hypothesized (hypotheses are diagnostic only); applicable
variables, units, regime, domain and boundary conditions; a candidate-independent
definition with tolerances and budget; and one of `pass`, `fail`, `unknown`,
`not_applicable`, `evaluation_error`, with reproducible evidence. Cards are frozen
before viewing methods or candidates.

Implemented: dimensional homogeneity, fixed-domain real/finite probes, and declared
sign constraints on `lhs`, `rhs` or `residual`. Missing units (including unknown
coefficient units) give `unknown`; known contradictions give `fail`; evaluator
exceptions give `evaluation_error`, never a physical failure. Numeric literals other
than -1/0/1 have unknown units unless a reviewed card sets
`numeric_literal_policy="dimensionless"`. Probes are bounded diagnostics, not proofs;
unsimplified parse trees keep removable singularities such as `x/x` detectable.
Candidate text is parsed with an AST allowlist.

The optional LLM judge is dependency-injected and offline. It receives a hashed
payload with the normalized equation, evidence, physical setting, units, assumptions
and check definitions, but no method identity, ground truth or dataset name;
responses containing protected fields are rejected. It may not override measured
evidence.

Not done: expert labels, judge comparison, any composite score. The blank
annotation-sheet generator (`scripts/generate_physical_credibility_challenges.py`:
equivalent rewrites, wrong signs, missing/redundant terms, invalid domains) was
removed on 2026-10-20 and remains in commit `718588b`; generator intent
is not a label. Validation should compare numeric-only, direct-LLM and
evidence-assisted judges on expert agreement, violation detection, unsupported
claims, abstention and sensitivity to order, renaming and equivalent forms.
