"""Benchmark contracts: coverage, independent holdouts, adapters and recovery."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_helpers import PDE_METHODS, SR_METHODS, make_case, mock_target_workers

import run_benchmark as benchmark
from kd.dataset import GridPDEDataset, ODEDataset, TabularRegressionDataset


def test_full_matrix_covers_catalog_and_examples():
    from kd.dataset import DATASET_REGISTRY

    catalog, excluded = benchmark.dataset_catalog()
    cases = benchmark.build_experiments(catalog, datasets=list(catalog))
    assert set(DATASET_REGISTRY) <= set(catalog)
    assert set(benchmark.BASELINES) == {c["model"] for c in cases}
    assert set(catalog) - {"rubber_test"} == {c["dataset"] for c in cases}
    assert {c["task"] for c in cases} == {"sr", "ode", "pde", "steady_pde", "green"}
    assert "wave_breaking" in catalog and "advection_diffusion" in catalog
    assert "advection_diffusion" not in excluded
    assert len({c["name"] for c in cases}) == len(cases)
    for spec in benchmark.BASELINES.values():
        assert (benchmark.ROOT / "examples" / spec["example"]).is_file()


def test_domain_datasets_are_included_in_the_full_matrix():
    catalog, _ = benchmark.dataset_catalog()
    expected = {
        "cyt_flatplate": ("sr", SR_METHODS),
        "cyt_naca0012": ("sr", SR_METHODS),
        "solid_dif": ("sr", SR_METHODS),
        "solid_strain_stress": ("sr", SR_METHODS),
        "solid_hardening": ("sr", SR_METHODS),
        "vgs_I_0-100": ("pde", PDE_METHODS),
        "vgs_I_100-200": ("pde", PDE_METHODS),
        "vgs_II_0-1000": ("pde", PDE_METHODS),
        "vgs_II_1000-2000": ("pde", PDE_METHODS),
    }

    cases = benchmark.build_experiments(catalog, datasets=list(expected))
    for dataset, (task, methods) in expected.items():
        selected = [case for case in cases if case["dataset"] == dataset]
        assert {case["model"] for case in selected} == methods
        assert len(selected) == len(methods)
        assert {case["task"] for case in selected} == {task}


def test_selection_pairing_and_config_identity():
    catalog, _ = benchmark.dataset_catalog()
    cases = benchmark.build_experiments(
        catalog, models=["gplearn"], datasets=["rubber_*"], seeds=[3, 3, 4]
    )
    assert len(cases) == 2
    assert {c["dataset"] for c in cases} == {"rubber_train"}
    assert [c["model_params"]["random_state"] for c in cases] == [3, 4]
    changed = make_case(config={"models": {"gplearn": {"generations": 7}}})
    assert changed["name"] != make_case()["name"]
    with pytest.raises(ValueError, match="No model matches"):
        benchmark.build_experiments(catalog, models=["typo"])
    evaluated = make_case(config={"evaluation": {"Koza-2": {
        "information_criteria": {"n_free_parameters": 2,
                                 "likelihood_model": "gaussian_mle_variance"}
    }}})
    assert evaluated["evaluation"]["information_criteria"]["n_free_parameters"] == 2


def test_repository_has_one_config_per_baseline():
    settings, path = benchmark.load_benchmark_config()
    configs = benchmark.load_baseline_configs(settings["baseline_config_dir"])
    assert path == benchmark.DEFAULT_CONFIG_FILE
    assert set(configs) == set(benchmark.BASELINES)
    assert all(configs[name]["name"] == name for name in configs)
    full = make_case(model="dso", profile="full")
    assert full["model_params"]["n_samples"] == 2_000_000
    assert full["run_params"]["max_train_samples"] is None


def test_device_assignment_is_recorded_and_cpu_only_models_reject_cuda():
    catalog, _ = benchmark.dataset_catalog()
    case = benchmark.build_experiments(
        catalog, models=["dso"], datasets=["Koza-2"], devices={"dso": "cuda:3"}
    )[0]
    assert case["device"] == "cuda:3"
    assert case["model_params"]["device"] == "cuda:3"
    with pytest.raises(ValueError, match="does not support CUDA"):
        benchmark.build_experiments(
            catalog, models=["gplearn"], datasets=["Koza-2"], devices={"gplearn": "cuda:0"}
        )


def test_total_config_and_cli_device_override(tmp_path, lightweight_cli_environment):
    config = tmp_path / "server.json"
    config.write_text(
        json.dumps(
            {
                "profile": "full",
                "models": ["dso"],
                "datasets": ["Koza-2"],
                "devices": {"dso": "cuda:7"},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    assert (
        benchmark.main(
            [
                "--config",
                str(config),
                "--device",
                "dso=cpu",
                "--output-dir",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    manifest = json.loads((output / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assert manifest["profile"] == "full"
    assert manifest["devices"] == {"dso": "cpu"}
    assert manifest["cases"][0]["model_params"]["n_samples"] == 2_000_000


def test_legacy_override_config_migrates_device(tmp_path):
    config = tmp_path / "legacy.json"
    config.write_text(
        json.dumps({"models": {"dso": {"n_samples": 17, "device": "cuda:2"}}}), encoding="utf-8"
    )
    settings, _ = benchmark.load_benchmark_config(config)
    assert settings["devices"]["dso"] == "cuda:2"
    assert settings["overrides"]["models"]["dso"] == {"n_samples": 17}


def test_tabular_holdout_respects_groups_and_train_cap():
    X = np.arange(80).reshape(40, 2)
    groups = np.repeat(["curve_a", "curve_b", "curve_c", "curve_d"], 10)
    data = TabularRegressionDataset("solid_dif", X, X[:, 0], groups=groups)
    case = make_case(dataset="solid_dif", config={"run": {"max_train_samples": 5}})
    problem = next(benchmark.regression_problems(data, case))
    train_ids = (problem["X_train"][:, 0] / 2).astype(int)
    test_ids = (problem["X_test"][:, 0] / 2).astype(int)
    assert not set(groups[train_ids]) & set(groups[test_ids])
    assert len(train_ids) == 5 and len(test_ids) == 10
    assert problem["split"] == "group_holdout"


def test_regression_metrics_and_exact_symbolic_recovery():
    scores = benchmark.regression_metrics([1, 2, 3], [1, 2, 4])
    assert scores["test_nrmse"] == pytest.approx(np.sqrt(scores["test_mse"] / (2 / 3)))
    assert scores["test_r2"] == pytest.approx(0.5)
    recovered = benchmark.expression_metrics("add(mul(X0, X0), sub(X0, X0))", "x1**2", ["x1"])
    assert recovered["exact_recovery"] == 1
    assert recovered["structural_recovery"] == 1
    assert recovered["algebraic_exact_recovery"] is None
    assert recovered["approximate_equivalence"] == 1
    assert recovered["coefficient_error"] == 0
    assert recovered["recovery_evaluator_status"] == "evaluated"
    assert recovered["expression_complexity"] == 7
    partial = benchmark.regression_metrics([1, 2, 3], [1, np.nan, 3])
    assert partial["prediction_finite_coverage"] == pytest.approx(2 / 3)
    assert "test_mse" not in partial


def test_sr_recovery_separates_structure_from_coefficients():
    close = benchmark.expression_metrics(
        "sin(1.4999994*x1)*cos(0.49999747*x2)",
        "sin(1.5*x1)*cos(0.5*x2)",
        ["x1", "x2"],
    )
    assert close["exact_recovery"] == 1
    assert close["structural_recovery"] == 1
    assert close["algebraic_exact_recovery"] is None
    assert close["coefficient_error"] < 1e-5

    approximate_constant = benchmark.expression_metrics(
        "x1 + sin(x1**2) + 0.33333334",
        "1/3 + x1 + sin(x1**2)",
        ["x1"],
    )
    assert approximate_constant["exact_recovery"] == 1
    assert approximate_constant["algebraic_exact_recovery"] is None
    assert approximate_constant["approximate_equivalence"] == 1
    assert approximate_constant["coefficient_error"] < 1e-7

    wrong = benchmark.expression_metrics("2*x1**3", "3*x1**2", ["x1"])
    assert wrong["exact_recovery"] == 0
    assert wrong["coefficient_error"] is None


def test_physo_legacy_pretty_expression_parsing():
    recovered = benchmark.expression_metrics(
        "x₁⋅(x₁ + x₁ + x₁)", "3.14159265358979323846*x1*x1", ["x1"]
    )
    assert recovered["recovery_evaluator_status"] == "evaluated"
    assert recovered["exact_recovery"] == 1
    assert recovered["coefficient_error"] == pytest.approx(abs(3 - np.pi) / np.pi)

    missing_constant = benchmark.expression_metrics(
        "x₁ + sin(x₁⋅x₁)", "1/3 + x1 + sin(x1**2)", ["x1"]
    )
    assert missing_constant["exact_recovery"] == 0
    assert str(benchmark.expression_sympy("x₁² + x₂⁻³", ["x1", "x2"])) == "x1**2 + x2**(-3)"

    # A line-positioned fraction cannot be flattened without changing meaning.
    assert benchmark.expression_sympy(" x₁\n────\n x₂", ["x1", "x2"]) is None


def test_gplearn_exp_primitive_and_physo_machine_expression():
    model = benchmark._new_model(
        "gplearn",
        {
            "population_size": 10,
            "generations": 1,
            "function_set": ["add", "exp"],
            "const_range": [-10.0, 10.0],
            "init_depth": [2, 6],
            "random_state": 0,
        },
    )
    assert {
        function if isinstance(function, str) else function.name
        for function in model.function_set
    } == {"add", "exp"}
    assert model.const_range == (-10.0, 10.0)
    assert model.init_depth == (2, 6)

    class FakeExpression:
        def get_infix_sympy(self, **kwargs):
            import sympy as sp

            assert kwargs == {"do_simplify": True, "evaluate_consts": True}
            return np.asarray([sp.Symbol("x1") + sp.Float("0.33333334")], dtype=object)

    assert benchmark._physo_expression_text(FakeExpression()) == "x1 + 0.33333334"


def test_physo_constant_export_does_not_mutate_prediction_state():
    from types import SimpleNamespace

    calls = []

    class DeviceValues:
        def detach(self):
            calls.append("detach")
            return self

        def cpu(self):
            calls.append("cpu")
            return np.array([[0.731]])

    class Expression:
        def __init__(self):
            self.free_consts = SimpleNamespace(class_values=DeviceValues(), spe_values=DeviceValues())

        def get_infix_sympy(self, **kwargs):
            assert isinstance(self.free_consts.class_values, np.ndarray)
            return ["0.731+x1"]

    original = Expression()
    original_table = original.free_consts
    assert benchmark._physo_expression_text(original) == "0.731+x1"
    assert original.free_consts is original_table
    assert isinstance(original.free_consts.class_values, DeviceValues)
    assert calls == ["detach", "cpu", "detach", "cpu"]


def test_physo_export_simplifies_real_log_exp_without_forcing_branches():
    import sympy as sp

    class Expression:
        def __init__(self, symbolic):
            self.symbolic = symbolic

        def get_infix_sympy(self, **kwargs):
            return [self.symbolic]

    x, y = sp.symbols("x1 x2")
    wrapped = sp.log(sp.Float("2.07715672727505") * sp.exp(sp.Float("1.23456789004864") * x))
    exported = benchmark._physo_expression_text(Expression(wrapped))
    metrics = benchmark.expression_metrics(exported, "0.731+1.23456789*x1", ["x1"])
    assert metrics["exact_recovery"] == 1
    assert metrics["coefficient_error"] < 1e-5
    original_values = sp.lambdify(x, wrapped, "numpy")(np.array([-3., 0., 3.]))
    exported_values = sp.lambdify(x, sp.sympify(exported), "numpy")(np.array([-3., 0., 3.]))
    np.testing.assert_allclose(exported_values, original_values, rtol=1e-14)
    # Real factors alone do not justify log(x*y) = log(x)+log(y).
    assert benchmark._physo_expression_text(Expression(sp.log(x*y))) == "log(x1*x2)"


def test_physo_preserves_declared_ode_state_names(monkeypatch):
    from types import ModuleType, SimpleNamespace

    import torch

    physo = ModuleType("physo")
    physo.config = SimpleNamespace(config0=SimpleNamespace(config0={}))

    class Expression:
        def get_infix_sympy(self, **kwargs):
            import sympy as sp

            return [sp.Symbol("q") + sp.Symbol("v")]

        def __call__(self, X):
            return X.sum(axis=0)

    def fit(X, y, **kwargs):
        assert kwargs["X_names"] == ["q", "v"]
        return Expression(), SimpleNamespace()

    physo.SR = fit
    learn = ModuleType("physo.learn")
    monitoring = ModuleType("physo.learn.monitoring")
    physo.learn, learn.monitoring = learn, monitoring
    for module in (physo, learn, monitoring):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    X = np.array([[1., 2.], [3., 4.]])
    problem = dict(X_train=X, y_train=X.sum(axis=1), X_test=X, y_test=X.sum(axis=1),
                   variable_names=["q", "v"], target="d(q)/dt", split="synthetic",
                   metadata={}, ground_truth="q+v")
    case = dict(model="physo", model_params={"device": "cpu"}, task="ode",
                dataset="development_ode", seed=0, run_params={})
    result = benchmark.run_regression(problem, case)
    assert result["exact_recovery"] == 1
    assert result["test_mse"] == 0
    assert torch.is_tensor(Expression()(torch.as_tensor(X.T)))


def test_physo_aliases_names_over_token_limit(monkeypatch):
    from types import ModuleType, SimpleNamespace

    import sympy as sp

    physo = ModuleType("physo")
    physo.config = SimpleNamespace(config0=SimpleNamespace(config0={}))

    class Expression:
        def get_infix_sympy(self, **kwargs):
            return [sp.Symbol("x0") + sp.Symbol("infected")]

        def __call__(self, X):
            return X.sum(axis=0)

    def fit(X, y, **kwargs):
        # PhySO's MAX_NAME_SIZE rejects "susceptible" (11 chars).
        assert kwargs["X_names"] == ["x0", "infected"]
        return Expression(), SimpleNamespace()

    physo.SR = fit
    learn = ModuleType("physo.learn")
    monitoring = ModuleType("physo.learn.monitoring")
    physo.learn, learn.monitoring = learn, monitoring
    for module in (physo, learn, monitoring):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    X = np.array([[1., 2.], [3., 4.]])
    problem = dict(X_train=X, y_train=X.sum(axis=1), X_test=X, y_test=X.sum(axis=1),
                   variable_names=["susceptible", "infected"], target="d(infected)/dt",
                   split="synthetic", metadata={}, ground_truth="susceptible+infected")
    case = dict(model="physo", model_params={"device": "cpu"}, task="ode",
                dataset="development_ode", seed=0, run_params={})
    result = benchmark.run_regression(problem, case)
    assert sp.sympify(result["expression"]).free_symbols == {
        sp.Symbol("susceptible"), sp.Symbol("infected")}
    assert result["exact_recovery"] == 1


def test_declared_benchmark_search_space_is_adapted_without_truth_inspection():
    metadata = {"benchmark_function_set": ["add", "mul", "n2", "exp", "1.0", "const"]}
    gp = benchmark._dataset_search_space(
        {"use_dataset_function_set": True, "function_set": ["sin"], "const_range": [-1, 1]},
        metadata,
        "gplearn",
    )
    assert gp["function_set"] == ["add", "mul", "n2", "exp"]
    assert gp["const_range"] == [-1, 1]

    physo = benchmark._dataset_search_space(
        {
            "use_dataset_function_set": True,
            "op_names": ["sin"],
            "fixed_consts": [9.0],
            "free_consts_names": ["c0"],
        },
        metadata,
        "physo",
    )
    assert physo["op_names"] == ["add", "mul", "n2", "exp"]
    assert physo["fixed_consts"] == [1.0]
    assert physo["free_consts_names"] == ["c0"]


def test_reference_repair_is_opt_in_and_keeps_fit_constants():
    metadata = {"benchmark_function_set": ["add", "mul", "sin"]}
    base = {"use_dataset_function_set": True, "const_range": [-10, 10]}
    declared = benchmark._dataset_search_space(base, metadata, "gplearn", "sqrt(x1)")
    assert declared["function_set"] == ["add", "mul", "sin"]
    assert declared["const_range"] is None

    repaired = benchmark._dataset_search_space(
        {
            **base,
            "search_space_policy": "declared_plus_reference",
            "keep_constant_range": True,
        },
        metadata,
        "gplearn",
        "sqrt(x1)",
    )
    assert repaired["function_set"] == ["add", "mul", "sin", "sqrt"]
    assert repaired["const_range"] == [-10, 10]
    assert "search_space_policy" not in repaired
    assert "keep_constant_range" not in repaired


def test_pyoperon_uses_declared_grammar_with_native_operator_names():
    params = benchmark._dataset_search_space(
        {"use_dataset_function_set": True, "allowed_symbols": "add,variable"},
        {"benchmark_function_set": ["add", "n2", "n3", "expneg", "const"]},
        "pyoperon",
    )
    assert params["allowed_symbols"] == "add,square,pow,exp,sub,constant,variable"


def test_model_dataset_overrides_apply_only_to_matching_cases():
    config = {"models": {"gplearn": {"population_size": 1000}},
              "model_datasets": {"gplearn": {"Korns-*": {"population_size": 600}}}}
    assert make_case(dataset="Korns-1", config=config)["model_params"]["population_size"] == 600
    assert make_case(dataset="Nguyen-8", config=config)["model_params"]["population_size"] == 1000


def test_pysr_uses_declared_grammar_with_native_operator_names():
    params = benchmark._dataset_search_space(
        {"use_dataset_function_set": True},
        {"benchmark_function_set": ["add", "mul", "inv", "n2", "n3", "expneg"]},
        "pysr",
    )
    assert params["binary_operators"] == ["+", "*", "/", "-"]
    assert params["unary_operators"] == ["square", "cube", "exp"]


def test_physo_can_retain_fit_constants_when_adapting_operators():
    params = benchmark._dataset_search_space(
        {"use_dataset_function_set": True, "keep_free_constants": True,
         "keep_fixed_consts": True, "fixed_consts": [1.0],
         "free_consts_names": ["c0", "c1"],
         "free_consts_init_val": [1.0, 1.0]},
        {"benchmark_function_set": ["add", "sqrt", "2.0"]},
        "physo",
    )
    assert params["op_names"] == ["add", "sqrt"]
    assert params["fixed_consts"] == [1.0, 2.0]
    assert params["free_consts_names"] == ["c0", "c1"]


def test_dso_preserves_declared_constant_and_poly_terminals():
    params = benchmark._dataset_search_space(
        {"use_dataset_function_set": True},
        {"benchmark_function_set": ["add", "n2", "2.0", "const", "poly"]},
        "dso",
    )
    assert params["function_set"] == ["add", "n2", "2.0", "const", "poly"]


def test_discover_and_symbolicgpt_resolve_only_executable_dataset_operators():
    metadata = {"benchmark_function_set": ["add", "sin", "n2", "sqrt", "tanh", "const"]}
    params = {"use_dataset_function_set": True, "search_space_policy": "declared"}
    dscv = benchmark._dataset_search_space(params, metadata, "dscv")
    assert dscv["binary_operators"] == ["add"]
    assert dscv["unary_operators"] == ["sin", "n2", "sqrt", "tanh"]

    spr = benchmark._dataset_search_space(params, metadata, "spr")
    assert spr["binary_operators"] == ["add_t"]
    assert spr["unary_operators"] == ["n2_t"]

    symbolicgpt = benchmark._dataset_search_space(params, metadata, "symbolicgpt")
    assert symbolicgpt["op_list"] == ["add", "sin", "pow", "sqrt"]


def test_symbolicgpt_reference_repair_is_opt_in():
    metadata = {"benchmark_function_set": ["add", "sin"]}
    base = {"use_dataset_function_set": True}
    declared = benchmark._dataset_search_space(base, metadata, "symbolicgpt", "sqrt(x1)")
    repaired = benchmark._dataset_search_space(
        {**base, "search_space_policy": "declared_plus_reference"},
        metadata, "symbolicgpt", "sqrt(x1)",
    )
    assert declared["op_list"] == ["add", "sin"]
    assert repaired["op_list"] == ["add", "sin", "sqrt"]


def test_cli_search_space_policy_override_is_recorded(tmp_path, lightweight_cli_environment):
    config = benchmark.ROOT / "configs/benchmark/tuning/gplearn_dataset_repaired.json"
    assert benchmark.main([
        "--config", str(config), "--datasets", "Nguyen-8", "--dry-run",
        "--search-space-policy", "declared", "--output-dir", str(tmp_path),
    ]) == 0
    manifest = json.loads((tmp_path / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assert manifest["search_space_policy_override"] == "declared"
    assert manifest["cases"][0]["model_params"]["search_space_policy"] == "declared"


def test_ode_holds_out_whole_trajectories_and_fits_each_derivative():
    trajectories = []
    for i in range(5):
        t = np.linspace(0, 1, 9 + i)
        trajectories.append(
            {
                "id": f"trial{i}",
                "t": t,
                "state": np.array([t * t + i, 2 * t]),
                "params": {"mass": i + 1},
            }
        )
    data = ODEDataset("ball_drop", trajectories, ["h", "v"], param_names=["mass"])
    problems = list(benchmark.regression_problems(data, make_case(dataset="ball_drop")))
    assert [p["target"] for p in problems] == ["d(h)/dt", "d(v)/dt"]
    for p in problems:
        assert p["split"] == "trajectory_holdout"
        assert not set(p["metadata"]["train_trajectories"]) & set(
            p["metadata"]["test_trajectories"]
        )
        assert not set(p["X_train"][:, 2]) & set(p["X_test"][:, 2])
    np.testing.assert_allclose(problems[0]["y_train"], problems[0]["X_train"][:, 1], atol=1e-12)
    np.testing.assert_allclose(problems[1]["y_test"], 2, atol=1e-12)


def test_rubber_uses_official_test_only(monkeypatch):
    train = TabularRegressionDataset("rubber_train", [[0], [1]], [0, 2])
    test = TabularRegressionDataset("rubber_test", [[2], [3]], [4, 6])
    import kd.dataset

    monkeypatch.setattr(
        kd.dataset, "load_dataset", lambda name: test if name == "rubber_test" else None
    )
    p = next(benchmark.regression_problems(train, make_case(dataset="rubber_train")))
    np.testing.assert_array_equal(p["X_train"], train.X)
    np.testing.assert_array_equal(p["X_test"], test.X)
    assert p["metadata"]["test_dataset"] == "rubber_test"


def scalar_grid():
    x, t = np.linspace(1, 2, 8), np.linspace(0, 1, 9)
    u = 10 * x[:, None] + t[None, :]
    return GridPDEDataset("toy", None, None, 0, x=x, t=t, usol=u, legacy=True)


def test_pde_temporal_holdout_residual_structure_and_rollout():
    data = scalar_grid()
    train, evaluation, split = benchmark.temporal_block_holdout(data, 0.2)
    assert split == 7
    np.testing.assert_array_equal(train.t, data.t[:split])
    np.testing.assert_array_equal(evaluation.t, data.t[split - 1 :])
    np.testing.assert_array_equal(evaluation.usol[..., 1:], data.usol[..., split:])

    residual = benchmark.pde_equation_residual("u_t = 1", evaluation)
    assert residual["equation_residual_nrmse"] == pytest.approx(0, abs=1e-12)
    metadata = {"boundary_conditions": {"type": "periodic"},
                "endpoint_convention": "periodic_endpoint_excluded",
                "spatial_discretization": "spectral_fft",
                "solver": {"method": "RK45", "rtol": 1e-8, "atol": 1e-10, "max_step": None},
                "reference_nrmse_tolerance": 1e-8}
    rollout = benchmark.symbolic_pde_rollout_metrics("u_t = 1", data, split, metadata, "1")
    assert rollout["equation_rollout_nrmse"] == pytest.approx(0, abs=1e-12)
    assert rollout["equation_rollout_steps"] == 2

    structure = benchmark.pde_structure_metrics("u_t = -0.9*u*u_x + 0.11*u_xx", "-u*u_x + 0.1*u_xx")
    assert structure["term_support_accuracy"] == 1
    assert structure["pde_support_recovery"] == 1
    assert structure["exact_symbolic_recovery"] == 1
    assert structure["exact_symbolic_recovery_semantics"].startswith("legacy alias")
    assert structure["coefficient_error"] == pytest.approx(0.1)

    wrong_structure = benchmark.pde_structure_metrics(
        "u_t = -u*u_x + 0.1*u_xx + u", "-u*u_x + 0.1*u_xx"
    )
    assert wrong_structure["exact_symbolic_recovery"] == 0


def test_pde_residual_reports_nonfinite_coverage_without_subset_score():
    x, t = np.linspace(0, 1, 8), np.linspace(0, 1, 9)
    field = np.broadcast_to(x[:, None], (len(x), len(t)))
    data = GridPDEDataset("singular", None, None, 0, x=x, t=t, usol=field, legacy=True)
    with np.errstate(all="ignore"):
        residual = benchmark.pde_equation_residual("u_t = 1/u", data)
    assert 0 < residual["equation_residual_points"] < residual["equation_residual_total_points"]
    assert residual["equation_residual_total_points"] > 0
    assert 0 < residual["equation_residual_finite_coverage"] < 1
    assert "equation_residual_mse" not in residual


def test_sindy_pde_adapter_aligns_derivatives_and_discovers_rhs():
    x = np.linspace(0, 1, 21)
    t = np.linspace(0, 1, 21)
    u = x[:, None] + 2 * t[None, :]
    data = GridPDEDataset("toy", None, None, 0, x=x, t=t, usol=u, legacy=True)
    X, y, names = benchmark.pde_sindy_problem(data, derivative_order=2, trim_boundary=2)
    assert names == ["u", "u_x", "u_xx"]
    assert X.shape == (17 * 17, 3)
    np.testing.assert_allclose(y, 2, atol=1e-12)

    case = make_case(model="sindy", dataset="kdv")
    row = benchmark.run_pde(data, case)
    assert row["expression"].startswith("u_t = ")
    assert row["equation_residual_mse"] == pytest.approx(0, abs=1e-8)


def test_pdefind_uses_configured_terms_for_fit_and_rollout():
    from kd.model.kd_pdefind import PDEFindModel

    config_path = Path(__file__).resolve().parents[1] / "configs/benchmark/baselines/pdefind.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert not {"alpha", "max_iter"} & config["model"].keys()
    for profile in config.get("profiles", {}).values():
        assert not {"alpha", "max_iter"} & profile.get("model", {}).keys()

    data = scalar_grid()
    model = PDEFindModel(derivative_order=1, terms=["u_x"], threshold=0)
    model.fit(data)
    assert model._feature_names == ["u_x"]
    np.testing.assert_allclose(
        model.predict(data.usol[:, 0], 0.1), data.usol[:, 0] + 0.1, atol=1e-10
    )
    restricted = PDEFindModel(derivative_order=2, threshold=0)
    restricted.fit(data)
    assert "u_xxx" not in restricted._feature_names
    assert "u*u_xxx" not in restricted._feature_names

    with pytest.warns(UserWarning, match="ignores alpha, max_iter"):
        legacy = PDEFindModel(derivative_order=1, terms=["u_x"], threshold=0,
                              alpha=1e-5, max_iter=500)
    legacy.fit(data)
    np.testing.assert_array_equal(legacy.coefficients(), model.coefficients())
    np.testing.assert_array_equal(legacy.predict(data.usol[:, 0], 0.1),
                                  model.predict(data.usol[:, 0], 0.1))

    case = make_case(
        model="pdefind", dataset="kdv",
        config={"models": {"pdefind": {
            "terms": ["u_x"], "candidate_space_label": "reference_diagnostic",
        }}},
    )
    row = benchmark.run_pde(data, case)
    assert row["search_space"] == {
        "policy": "reference_diagnostic",
        "library": {"derivative_order": 3, "terms": ["u_x"], "resolved_terms": ["u_x"]},
    }


def test_deepmod_uses_time_first_and_aligned_targets(monkeypatch):
    class Capture:
        best_equation_ = "u_t = 1"

        def fit(self, X, y):
            np.testing.assert_allclose(y[:, 0], 10 * X[:, 1] + X[:, 0])

    monkeypatch.setattr(benchmark, "_new_model", lambda *args: Capture())
    row = benchmark.run_pde(scalar_grid(), make_case(model="deepmod", dataset="kdv"))
    assert row["expression"] == "u_t = 1"
    assert "test_mse" not in row


def test_multidimensional_fields_are_not_flattened():
    coords = {"x": np.linspace(0, 1, 5), "y": np.linspace(0, 1, 6), "t": np.linspace(0, 1, 7)}
    data = GridPDEDataset("two_fields", None, None, 0, coords=coords, usol=np.zeros((2, 5, 6, 7)))
    with pytest.raises(benchmark.SkipCase, match="scalar field"):
        benchmark.prepare_pde(data, "pdefind")
    with pytest.raises(benchmark.SkipCase, match="anisotropic"):
        benchmark.prepare_pde(data, "pdenet")


def test_generated_pde_instances_are_preserved():
    case = make_case(
        model="pdefind",
        dataset="pdeformer_sinus",
        config={"datasets": {"pdeformer_sinus": {"n_pde": 2, "n_x": 16, "n_t": 5}}},
    )
    instances = list(benchmark._load_instances(case))
    assert [name for name, _ in instances] == ["pdeformer_sinus/0000", "pdeformer_sinus/0001"]
    assert all(d.usol.shape == (16, 5) for _, d in instances)


def test_failure_does_not_erase_other_instances(monkeypatch, tmp_path):
    case = make_case(model="pdefind", dataset="pdeformer_sinus")
    monkeypatch.setattr(
        benchmark, "_load_instances", lambda c: iter([("bad", None), ("good", scalar_grid())])
    )

    def run(data, case):
        if data is None:
            raise ValueError("broken instance")
        return {"expression": "u_t = 1"}

    monkeypatch.setattr(benchmark, "run_pde", run)
    rows = benchmark.run_case(case, tmp_path)
    assert [r["status"] for r in rows] == ["error", "ok"]
    assert [r["instance"] for r in rows] == ["bad", "good"]
    # RSS backends are optional; an unavailable measurement stays null rather
    # than being fabricated as zero.
    assert all(r["peak_memory_mb"] is None or r["peak_memory_mb"] > 0 for r in rows)


def test_missing_dependency_is_reported(monkeypatch, tmp_path):
    case = make_case(model="pdefind", dataset="kdv")
    monkeypatch.setattr(benchmark, "_load_instances", lambda c: iter([("kdv", scalar_grid())]))

    def fail(*args):
        raise ModuleNotFoundError("optional_baseline_dependency")

    monkeypatch.setattr(benchmark, "_new_model", fail)
    rows = benchmark.run_case(case, tmp_path)
    assert rows[0]["status"] == "skipped"
    assert "optional_baseline_dependency" in rows[0]["error"]


def test_timeout_preserves_completed_targets(monkeypatch, tmp_path):
    case = make_case(model="sindy", dataset="ode_core_oscillator")
    calls = mock_target_workers(monkeypatch, case, ["timeout", "ok"])
    rows = benchmark.execute_case(case, tmp_path, timeout=1)
    assert [r["status"] for r in rows] == ["timeout", "ok"]
    assert [r["stop_reason"] for r in rows] == ["hard_timeout", "budget_exhausted"]
    assert calls == ["i0000_t0000", "i0000_t0001"]


def test_resume_skips_successful_worker(monkeypatch, tmp_path):
    case = make_case()
    mock_target_workers(monkeypatch, case, ["ok"])
    rows = benchmark.execute_case(case, tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("A successful case should not launch another worker")

    monkeypatch.setattr(benchmark, "_launch_worker", forbidden)
    assert benchmark.execute_case(case, tmp_path, resume=True) == rows


@pytest.mark.parametrize("status", ["ok", "error", "timeout", "skipped"])
def test_resume_keeps_every_terminal_first_result(monkeypatch, tmp_path, status):
    case = make_case()
    mock_target_workers(monkeypatch, case, [status])
    rows = benchmark.execute_case(case, tmp_path, timeout=2)
    directory = tmp_path / "cases" / case["name"]
    original = (directory / "record.json").read_bytes()
    monkeypatch.setattr(benchmark, "_launch_worker", lambda *a, **k: pytest.fail("reran terminal target"))
    assert benchmark.execute_case(case, tmp_path, timeout=2, resume=True) == rows
    assert (directory / "record.json").read_bytes() == original
    with pytest.raises(FileExistsError, match="already attempted"):
        benchmark.execute_case(case, tmp_path, timeout=2)
    with pytest.raises(ValueError, match="timing policy"):
        benchmark.execute_case(case, tmp_path, timeout=3, resume=True)


@pytest.mark.parametrize("commit_first", [False, True])
def test_resume_after_parent_interruption_preserves_attempts(monkeypatch, tmp_path, commit_first):
    case = make_case(model="sindy", dataset="ode_core_chaotic")
    mock_target_workers(monkeypatch, case, ["timeout", "ok", "ok"],
                        interrupt_at=1, commit_first=commit_first)
    with pytest.raises(KeyboardInterrupt):
        benchmark.execute_case(case, tmp_path, timeout=2)
    directory = tmp_path / "cases" / case["name"]
    original = {path: path.read_bytes() for path in directory.glob("targets/**/attempts/**/*")
                if path.is_file()}
    calls = mock_target_workers(monkeypatch, case, ["ok", "ok"])
    rows = benchmark.execute_case(case, tmp_path, timeout=2, resume=True)
    assert calls == (["i0000_t0002"] if commit_first else ["i0000_t0001", "i0000_t0002"])
    assert [row["status"] for row in rows] == ["timeout", "ok", "ok"]
    assert rows[1]["attempt"] == (1 if commit_first else 2)
    from kd.benchmark_record import case_rows, legacy_bytes, legacy_values, read_record
    record = read_record(directory)
    evidence = dict(legacy_values(record))
    for path, value in original.items():
        key = path.relative_to(directory).as_posix()
        assert legacy_bytes(record, key, evidence[key]) == value
    assert case_rows(record) == rows


def test_target_identity_includes_instance_and_not_truth(monkeypatch, tmp_path):
    case = make_case(model="pdefind", dataset="pdeformer_sinus")
    specs = [benchmark._target_spec(f"generated/{i}", i, "PDE", 0, "u_x") for i in range(3)]
    calls = mock_target_workers(monkeypatch, case, ["ok", "timeout", "ok"], specs=specs)
    rows = benchmark.execute_case(case, tmp_path, timeout=2)
    assert len(set(calls)) == 3
    assert [row["instance"] for row in rows] == ["generated/0", "generated/1", "generated/2"]


def test_old_protocol_result_is_never_reused_or_overwritten(monkeypatch, tmp_path):
    case = make_case()
    path = tmp_path / "cases" / case["name"] / "result.json"
    benchmark.write_json(path, [{"status": "ok"}])
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Unversioned"):
        benchmark.execute_case(case, tmp_path, resume=True)
    assert path.read_bytes() == original
    legacy = dict(case)
    legacy.pop("execution_protocol_version")
    with pytest.raises(ValueError, match="Legacy case"):
        benchmark.execute_case(legacy, tmp_path, resume=True)


def test_manifest_rejects_changed_budget_without_overwriting(tmp_path):
    first = dict(execution_protocol_version=benchmark.EXECUTION_PROTOCOL_VERSION,
                 execution_policy=benchmark.execution_policy(10), cases=[make_case()])
    benchmark.save_manifest(tmp_path, first)
    original = (tmp_path / "benchmark_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="execution_policy"):
        benchmark.save_manifest(tmp_path, {**first, "execution_policy": benchmark.execution_policy(20)})
    assert (tmp_path / "benchmark_manifest.json").read_bytes() == original


def test_preparation_failure_keeps_declared_targets(monkeypatch, tmp_path):
    case = make_case(model="sindy", dataset="ode_core_chaotic")
    monkeypatch.setattr(benchmark, "_load_instances",
                        lambda c: (_ for _ in ()).throw(ValueError("bad data")))
    specs = benchmark._prepare_targets(case)
    assert len(specs) == 3
    assert all(spec["preparation_row"]["status"] == "error" for spec in specs)
    calls = mock_target_workers(monkeypatch, case, [], specs=specs)
    rows = benchmark.execute_case(case, tmp_path)
    assert not calls
    assert all(row["stop_reason"] == "error" and row["recovery_eligible"] for row in rows)


def test_generated_instance_count_survives_preparation_failure(monkeypatch):
    case = make_case(model="pdefind", dataset="pdeformer_sinus",
                     config={"datasets": {"pdeformer_sinus": {"n_pde": 3}}})
    monkeypatch.setattr(benchmark, "_load_instances",
                        lambda c: (_ for _ in ()).throw(ValueError("generator failure")))
    specs = benchmark._prepare_targets(case)
    assert len(specs) == 3
    assert len({spec["target_id"] for spec in specs}) == 3
    assert all(spec["preparation_row"]["target_manifest_complete"] for spec in specs)


def test_unlabelled_ode_setup_failure_keeps_state_count(monkeypatch):
    from types import SimpleNamespace

    case = make_case(model="sindy", dataset="ode_core_oscillator")
    case["ground_truth"] = None
    monkeypatch.setattr(benchmark, "_load_instances",
                        lambda c: [("ode", SimpleNamespace(state_vars=["a", "b"]))])
    monkeypatch.setattr(benchmark, "regression_problems",
                        lambda *args: (_ for _ in ()).throw(ValueError("bad derivatives")))
    specs = benchmark._prepare_targets(case)
    assert [spec["target"] for spec in specs] == ["d(a)/dt", "d(b)/dt"]


def test_stop_reason_adapter_and_aggregate_contract():
    from types import SimpleNamespace

    case = make_case()
    rows = []
    for reason in benchmark.STOP_REASONS:
        assert benchmark._model_stop_reason(SimpleNamespace(stop_reason_=reason))["stop_reason"] == reason
        status = "timeout" if reason == "hard_timeout" else "error" if reason in {"error", "resource_limit"} else "ok"
        row = {**benchmark._base_row(case), "status": status, "stop_reason": reason}
        rows.append(benchmark._finalize_stop_reason(row))
    aggregate = benchmark.aggregate_results(rows)[0]
    assert all(aggregate["stop_reason_counts"][reason] == 1 for reason in benchmark.STOP_REASONS)
    assert sum(aggregate["stop_reason_rates"].values()) == pytest.approx(1)


def test_execution_protocol_versions_are_not_pooled():
    row = {**benchmark._base_row(make_case()), "status": "ok"}
    old = dict(row)
    old.pop("execution_protocol_version")
    hard_only = dict(row, execution_protocol_version="target-v1")
    groups = benchmark.aggregate_results([row, hard_only, old])
    assert {item["execution_protocol_version"] for item in groups} == {
        "target-v2", "target-v1", "legacy/unknown"
    }
    assert all(item["n_rows"] == 1 for item in groups)


def test_symbolicgpt_instance_cache_survives_isolated_target_calls(monkeypatch, tmp_path):
    case = make_case(model="symbolicgpt", dataset="ode_core_oscillator")
    case["model_params"]["reuse_pretraining_within_case"] = True
    hits = []
    monkeypatch.setattr(benchmark, "_load_instances", lambda c: [("instance", object())])
    monkeypatch.setattr(benchmark, "regression_problems",
                        lambda *args: [{"target": "a"}, {"target": "b"}])

    def regress(problem, case, *, pretrain_cache=None):
        hits.append(bool(pretrain_cache))
        pretrain_cache["trained"] = True
        return {"expression": "x1"}

    monkeypatch.setattr(benchmark, "run_regression", regress)
    for index, target in enumerate(["a", "b"]):
        spec = benchmark._target_spec("instance", 0, target, index, None)
        rows = benchmark.run_case(case, tmp_path / f"work_{index}", selection=spec,
                                  cache_root=tmp_path / "cache")
        assert rows[0]["status"] == "ok"
    assert hits == [False, True]


def test_strict_json_and_csv_keep_failed_rows(tmp_path):
    row = {**benchmark._base_row(make_case()), "test_mse": float("nan")}
    benchmark.save_summary(tmp_path, [row])
    text = (tmp_path / "benchmark_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in text and json.loads(text)[0]["test_mse"] is None
    assert "error" in (tmp_path / "benchmark_summary.csv").read_text(encoding="utf-8-sig")
    assert (tmp_path / "benchmark_aggregate.json").is_file()
    assert (tmp_path / "benchmark_aggregate.csv").is_file()
    assert (tmp_path / "benchmark_seed_family.json").is_file()
    assert (tmp_path / "benchmark_paired.json").is_file()


def test_aggregate_reports_method_rates_runtime_memory_and_recovery():
    case = make_case()
    rows = [
        {
            **benchmark._base_row(case),
            "status": "ok",
            "runtime": 2.0,
            "fit_seconds": 2.0,
            "peak_memory_mb": 100.0,
            "exact_recovery": 1,
            "exact_symbolic_recovery": 1,
        },
        {
            **benchmark._base_row(case),
            "status": "timeout",
            "runtime": 4.0,
            "fit_seconds": 4.0,
            "peak_memory_mb": 120.0,
            "exact_recovery": 0,
            "exact_symbolic_recovery": 0,
        },
    ]
    group = next(
        item
        for item in benchmark.aggregate_results(rows)
        if item["task"] == "sr" and item["model"] == "gplearn"
    )
    assert group["success_rate"] == 0.5
    assert group["denominator_unit"] == "target_row"
    assert group["n_cases"] == 1 and group["n_target_rows"] == 2
    assert group["timeout_rate"] == 0.5
    assert group["runtime_mean_seconds"] == 3
    assert group["peak_memory_max_mb"] == 120
    assert group["exact_recovery_rate"] == 0.5
    assert group["exact_recovery_eligible"] == 2
    assert group["exact_recovery_parse_coverage"] == 1
    assert group["exact_symbolic_recovery_rate"] is None


def test_pde_recovery_denominator_includes_failed_predeclared_cases():
    case = make_case(model="pdefind", dataset="kdv")
    ok = {
        **benchmark._base_row(case),
        "status": "ok",
        "recovery_evaluator_status": "parsed",
        "pde_support_recovery": 1,
        "exact_symbolic_recovery": 1,
    }
    failed = {**benchmark._base_row(case), "status": "timeout"}
    group = next(
        item
        for item in benchmark.aggregate_results([ok, failed])
        if item["task"] == "pde" and item["model"] == "pdefind"
    )
    assert group["success_rate"] == 0.5
    assert group["pde_support_recovery_eligible"] == 2
    assert group["pde_support_parse_coverage"] == 1
    assert group["pde_support_recovery_rate"] == 0.5
    assert group["exact_symbolic_recovery_rate"] == 0.5


def test_evaluator_failure_is_not_counted_as_algorithm_failure():
    case = make_case()
    parsed = {**benchmark._base_row(case), "status": "ok", "exact_recovery": 1}
    evaluator_bug = {**benchmark._base_row(case), "status": "ok", "recovery_evaluator_status": "error"}
    group = next(item for item in benchmark.aggregate_results([parsed, evaluator_bug])
                 if item["task"] == "sr" and item["model"] == "gplearn")
    assert group["exact_recovery_parse_coverage"] == 0.5
    assert group["exact_recovery_rate"] is None
    assert group["exact_recovery_conditional_rate"] == 1
    assert group["exact_recovery_lower_bound"] == 0.5


def test_skipped_unsupported_case_is_not_recovery_eligible():
    case = make_case()
    group = next(item for item in benchmark.aggregate_results([
        {**benchmark._base_row(case), "status": "skipped"}
    ]) if item["task"] == "sr" and item["model"] == "gplearn")
    assert group["exact_recovery_eligible"] == 0


def test_aggregate_does_not_pool_coefficient_metric_versions():
    rows = [dict(model="dso", task="sr", status="ok", coefficient_error=error,
                 coefficient_error_metric_version=version)
            for version, error in [(None, 2.0), ("1.0", 2.0), ("2.0", 0.0)]]
    groups = [group for group in benchmark.aggregate_results(rows) if group["model"] == "dso"]
    assert len(groups) == 3
    assert {group["coefficient_error_metric_version"]: group["coefficient_error_mean"]
            for group in groups} == {"legacy/unknown": 2.0, "1.0": 2.0, "2.0": 0.0}
    assert "coefficient_error_metric_version" in benchmark.CSV_FIELDS
    assert "coefficient_error_metric_version" in benchmark.AGGREGATE_FIELDS


def test_aggregate_does_not_pool_protocol_versions():
    case = make_case()
    current = {**benchmark._base_row(case), "status": "ok", "exact_recovery": 1}
    legacy = {**current, "metric_protocol_version": None, "exact_recovery": 0}
    groups = [item for item in benchmark.aggregate_results([current, legacy])
              if item["task"] == "sr" and item["model"] == "gplearn"]
    assert {item["metric_protocol_version"] for item in groups} == {benchmark.METRIC_PROTOCOL_VERSION, "legacy/unknown"}


def test_coefficient_recovery_has_declared_tolerances():
    close = benchmark.pde_structure_metrics("u_t=-1.02*u*u_x+0.098*u_xx", "-u*u_x+0.1*u_xx")
    far = benchmark.pde_structure_metrics("u_t=-0.8*u*u_x+0.1*u_xx", "-u*u_x+0.1*u_xx")
    assert close["coefficient_recovery"] == 1
    assert far["coefficient_recovery"] == 0


def test_pic_candidate_parser_handles_burgers_kdv_and_rejects_unknown_terms():
    burgers = benchmark.pde_pic_candidate("u_t=-u*u_x+0.1*u_xx")
    kdv = benchmark.pde_pic_candidate("u_t=-u*u_x-0.0025*u_xxx")
    assert dict(zip(*burgers)) == {"u_xx": 0.1, "u*u_x": -1.0}
    assert dict(zip(*kdv)) == {"u_xxx": -0.0025, "u*u_x": -1.0}
    with pytest.raises(ValueError, match="does not support"):
        benchmark.pde_pic_candidate("u_t=sin(u)")


def test_opt_in_pic_runner_records_components_without_changing_baseline_status(
    tmp_path, monkeypatch
):
    import types

    import kd.metrics as metrics

    dataset = GridPDEDataset(
        equation_name="kdv", pde_data=None, x=np.linspace(-1, 1, 4),
        t=np.linspace(0, 1, 4), usol=np.arange(16.0).reshape(4, 4),
        domain={"x": (-1, 1), "t": (0, 1)}, epi=0.0, legacy=True,
    )
    reference = types.SimpleNamespace(cache_key="cache-key")
    prepared = types.SimpleNamespace(
        reference=reference, reference_train_rmse=0.1,
        reference_train_normalized_rmse=0.01,
    )
    seen = {}

    def fake_prepare(coordinates, values, **kwargs):
        seen["coordinates"] = coordinates
        seen["cache_dir"] = kwargs["cache_dir"]
        return prepared

    def fake_evaluate(_prepared, terms, **kwargs):
        seen["terms"] = tuple(terms)
        return metrics.PICResult(
            "ok", 0.02, 0.2, 0.1, np.ones((2, 2)),
            np.asarray(kwargs["original_coefficients"]), np.array([-0.003, -1.1]),
            np.array([-0.0026, -1.01]), {"reference_cache_hit": 1.0}, "cache-key",
        )

    monkeypatch.setattr(metrics, "prepare_torch_pic_reference", fake_prepare)
    monkeypatch.setattr(metrics, "evaluate_torch_pic", fake_evaluate)
    case = {
        "seed": 7,
        "evaluation": {"physics_informed_pic": {
            "enabled": True, "cache_dir": str(tmp_path), "backend": {
                "reference_epochs": 1, "pinn_epochs": 1, "nx": 4, "nt": 4,
                "n_windows": 2,
            },
        }},
    }
    result = {"expression": "u_t=-u*u_x-0.0025*u_xxx", "status": "ok"}
    benchmark._apply_physics_informed_pic(result, dataset, case)
    assert result["status"] == "ok" and result["pic_status"] == "ok"
    assert result["pic"] == pytest.approx(0.02)
    assert seen["terms"] == ("u_xxx", "u*u_x")
    assert seen["coordinates"].shape == (16, 2)
    assert result["pic_reference_cache_hit"] is True


def test_pic_evaluator_bug_is_isolated_from_baseline_row(tmp_path, monkeypatch):
    import kd.metrics as metrics

    dataset = GridPDEDataset(
        equation_name="burgers", pde_data=None, x=np.linspace(-1, 1, 4),
        t=np.linspace(0, 1, 4), usol=np.arange(16.0).reshape(4, 4),
        domain={"x": (-1, 1), "t": (0, 1)}, epi=0.0, legacy=True,
    )

    def broken_prepare(*args, **kwargs):
        raise KeyError("corrupt evaluator state")

    monkeypatch.setattr(metrics, "prepare_torch_pic_reference", broken_prepare)
    case = {"seed": 0, "evaluation": {"physics_informed_pic": {
        "cache_dir": str(tmp_path), "backend": {
            "reference_epochs": 1, "pinn_epochs": 1, "nx": 4, "nt": 4,
            "n_windows": 2,
        },
    }}}
    result = {"expression": "u_t=-u*u_x+0.1*u_xx", "status": "ok"}
    benchmark._apply_physics_informed_pic(result, dataset, case)
    assert result["status"] == "ok"
    assert result["pic_status"] == "evaluator_error"
    assert "corrupt evaluator state" in result["pic_message"]


def test_information_criteria_require_provenance():
    from kd.evaluation import information_criteria
    with pytest.raises(ValueError, match="declare log_likelihood"):
        information_criteria(n_observations=10, n_free_parameters=2, residual_sum_squares=1)
    result = information_criteria(n_observations=10, n_free_parameters=2,
                                  residual_sum_squares=1,
                                  likelihood_model="gaussian_mle_variance")
    assert result["information_criterion_k"] == 3
    assert result["information_criterion_variance_parameters"] == 1
    row = {"test_mse": 0.5, "n_test": 20}
    benchmark._apply_information_criteria(row, {"likelihood_model": "gaussian_mle_variance"})
    assert row["information_criterion_status"] == "abstained_missing_parameter_count"
    benchmark._apply_information_criteria(
        row, {"n_free_parameters": 2, "likelihood_model": "gaussian_mle_variance",
              "likelihood_data_role": "training", "parameter_estimation": "maximum_likelihood",
              "n_observations": 10, "residual_sum_squares": 1}
    )
    assert row["information_criterion_status"] == "ok" and row["information_criterion_k"] == 3


def test_information_criteria_never_relabel_heldout_error_as_training_mle():
    row = {"test_mse": 0.5, "n_test": 20}
    benchmark._apply_information_criteria(row, {"n_free_parameters": 2,
                                               "likelihood_model": "gaussian_mle_variance"})
    assert row["information_criterion_status"] == "abstained_missing_training_mle_provenance"
    assert "aic" not in row


def test_ode_core_predeclares_truth_and_family_and_e2e_abstains_without_assets():
    case = make_case(model="sindy", dataset="ode_core_population")
    assert case["family"] == "population" and len(case["ground_truth"]) == 2
    assert all("beta" not in equation for equation in case["ground_truth"])
    with pytest.raises(benchmark.SkipCase, match="checkpoint_path"):
        benchmark._new_model("e2e", {})


def test_reporting_uses_exact_pairs_and_seed_denominators():
    from kd.evaluation import paired_comparison, seed_family_summary
    rows = [
        {"model": "a", "dataset": "d", "instance": "i", "target": "y", "seed": 0, "family": "f", "m": 1},
        {"model": "b", "dataset": "d", "instance": "i", "target": "y", "seed": 0, "family": "f", "m": 3},
        {"model": "a", "dataset": "d2", "instance": "j", "target": "y", "seed": 1, "family": "f", "m": 9},
    ]
    paired = paired_comparison(rows, "m", "a", "b")
    assert paired["n_pairs"] == 1 and paired["mean_difference_a_minus_b"] == -2
    summary = seed_family_summary(rows, "m")
    a_summary = next(item for item in summary if item["model"] == "a")
    assert a_summary["n_seeds"] == 2 and a_summary["n_target_rows"] == 2
    with pytest.raises(ValueError, match="duplicate pairing key"):
        paired_comparison([rows[0], dict(rows[0]), rows[1]], "m", "a", "b")


def test_shared_pde_rollout_requires_declared_boundary_conditions():
    from kd.evaluation.pde_rollout import rollout, validate_solver
    x, times = np.linspace(0, 1, 8), np.linspace(0, 0.2, 3)
    initial = np.ones_like(x)
    def rhs(state, coordinates, bc):
        return np.zeros_like(state)
    with pytest.raises(ValueError, match="boundary_conditions"):
        rollout(rhs, initial, x, times, boundary_conditions=None)
    result = validate_solver(rhs, initial, x, times,
                             boundary_conditions={"type": "periodic"},
                             reference=np.ones((len(x), len(times))), nrmse_tolerance=1e-10)
    assert result["validation_passed"] is True


@pytest.mark.parametrize("equation,decay", [("-1.25*u_x", 0.0), ("0.08*u_xx", 0.08)])
def test_validated_spectral_equation_rollout_on_periodic_analytic_solution(equation, decay):
    from kd.dataset import GridPDEDataset
    x = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    t = np.linspace(0, 0.2, 9)
    if decay:
        u = np.sin(x[:, None]) * np.exp(-decay * t[None, :])
    else:
        u = np.sin(x[:, None] - 1.25 * t[None, :])
    data = GridPDEDataset("analytic", None, None, 0, x=x, t=t, usol=u, legacy=True)
    metadata = {"boundary_conditions": {"type": "periodic"},
                "endpoint_convention": "periodic_endpoint_excluded",
                "spatial_discretization": "spectral_fft",
                "solver": {"method": "RK45", "rtol": 1e-8, "atol": 1e-10, "max_step": None},
                "reference_nrmse_tolerance": 1e-5}
    result = benchmark.symbolic_pde_rollout_metrics(equation, data, 4, metadata, equation)
    assert result["equation_rollout_status"] == "ok"
    assert result["equation_rollout_nrmse"] < 1e-5


def test_equation_rollout_abstains_without_metadata_or_failed_reference():
    data = scalar_grid()
    assert benchmark.symbolic_pde_rollout_metrics("1", data, 7)["equation_rollout_status"] == "abstained_missing_metadata"
    metadata = {"boundary_conditions": {"type": "periodic"},
                "endpoint_convention": "periodic_endpoint_excluded",
                "spatial_discretization": "spectral_fft",
                "solver": {"method": "RK45", "rtol": 1e-8, "atol": 1e-10, "max_step": None},
                "reference_nrmse_tolerance": 1e-12}
    result = benchmark.symbolic_pde_rollout_metrics("1", data, 7, metadata, "0")
    assert result["equation_rollout_status"] == "abstained_reference_validation_failed"


def test_multitarget_setup_failure_preserves_target_denominator(monkeypatch, tmp_path):
    case = make_case(model="gplearn", dataset="Koza-2")
    case.update(task="ode", ground_truth=["v", "-h"])
    monkeypatch.setattr(benchmark, "_load_instances", lambda c: iter([("ode", object())]))
    monkeypatch.setattr(benchmark, "regression_problems",
                        lambda *args: (_ for _ in ()).throw(ValueError("bad trajectories")))
    rows = benchmark.run_case(case, tmp_path)
    assert len(rows) == 2
    assert [row["ground_truth_expression"] for row in rows] == ["v", "-h"]
    assert all(row["recovery_eligible"] for row in rows)


def test_worker_timeout_preserves_remaining_ode_target_denominator(monkeypatch, tmp_path):
    case = make_case(model="sindy", dataset="ode_core_chaotic")
    calls = mock_target_workers(monkeypatch, case, ["timeout"] * 3)
    rows = benchmark.execute_case(case, tmp_path, timeout=10)
    assert len(rows) == 3
    assert {row["target"] for row in rows} == {"d(x)/dt", "d(y)/dt", "d(z)/dt"}
    assert all(row["status"] == "timeout" and row["recovery_eligible"] for row in rows)
    assert len(calls) == 3


@pytest.mark.parametrize("dataset", ["Koza-2", "ode_core_oscillator"])
def test_full_parallelism_reaches_cases_and_slot_manifest(dataset):
    from kd.benchmark_resources import PARALLELISM_PROTOCOL, slot_policy
    from scripts.run_slots import bind_case

    slots = {slot: slot_policy(slot) for slot in ("cpu", "gpu")}
    expected = {"gplearn": {"n_jobs": 4}, "pyoperon": {"n_threads": 4},
                "pysr": {"parallelism": "multiprocessing", "procs": 4, "deterministic": False},
                "llmsr": {"num_evaluators": 4}}
    for model, controls in expected.items():
        case = make_case(model=model, dataset=dataset, profile="full")
        assert all(case["model_params"][key] == value for key, value in controls.items())
        bound = bind_case(case, slots)
        assert all(bound["model_params"][key] == value for key, value in controls.items())
        assert bound["resource_policy"]["parallelism_protocol"] == PARALLELISM_PROTOCOL
        if model == "llmsr":
            assert bound["device"] == "cuda:0"
        assert bound["model_params"] == case["model_params"]


@pytest.mark.parametrize("model,key", [("gplearn", "n_jobs"), ("pyoperon", "n_threads"),
                                      ("pysr", "procs"), ("llmsr", "num_evaluators")])
def test_slot_binding_replaces_excess_parallelism_and_freezes_new_identity(model, key):
    import copy

    from kd.benchmark_resources import slot_policy
    from scripts.run_slots import bind_case

    slots = {slot: slot_policy(slot) for slot in ("cpu", "gpu")}
    case = make_case(model=model, profile="full", config={"models": {model: {key: 32}}})
    before = copy.deepcopy(case)
    bound = bind_case(case, slots)
    assert case == before and bound["model_params"][key] == 4
    assert bound["name"] != case["name"]
    changed = {k for k, value in before["model_params"].items() if bound["model_params"].get(k) != value}
    assert changed <= {key, "device"}


def test_smoke_search_budgets_remain_small_after_c7():
    from kd.benchmark_resources import slot_policy
    from scripts.run_slots import bind_case

    slots = {slot: slot_policy(slot) for slot in ("cpu", "gpu")}
    gp = bind_case(make_case(), slots)["model_params"]
    operon = bind_case(make_case(model="pyoperon"), slots)["model_params"]
    pysr = bind_case(make_case(model="pysr"), slots)["model_params"]
    assert (gp["population_size"], gp["generations"], gp["n_jobs"]) == (100, 2, 1)
    assert (operon["population_size"], operon["generations"], operon["n_threads"]) == (100, 2, 1)
    assert pysr["parallelism"] == "serial" and pysr["deterministic"] is True
    assert pysr["niterations"] == 2 and "procs" not in pysr


@pytest.mark.parametrize("reuse,protocol", [
    (False, "synthetic_per_fit"),
    (True, "synthetic_case_instance_reuse"),
])
def test_symbolicgpt_timeout_preserves_configured_protocol(monkeypatch, tmp_path, reuse, protocol):
    case = make_case(model="symbolicgpt", dataset="ode_core_oscillator")
    case["model_params"]["reuse_pretraining_within_case"] = reuse
    mock_target_workers(monkeypatch, case, ["timeout", "timeout"])
    rows = benchmark.execute_case(case, tmp_path, timeout=10)
    assert len(rows) == 2
    assert all(row["method_provenance"] == {
        "protocol": protocol, "cache_hit": None,
    } for row in rows)


def test_partial_worker_timeout_does_not_duplicate_completed_targets(monkeypatch, tmp_path):
    case = make_case(model="sindy", dataset="ode_core_oscillator")
    mock_target_workers(monkeypatch, case, ["ok", "timeout"])
    rows = benchmark.execute_case(case, tmp_path, timeout=10)
    assert [(row["target"], row["status"]) for row in rows] == [("d(x)/dt", "ok"), ("d(v)/dt", "timeout")]


def test_imports_do_not_eagerly_load_optional_models():
    code = "import run_benchmark, kd.dataset, kd.model, sys; assert 'deepymod' not in sys.modules; assert 'kd.model.kd_dscv' not in sys.modules; import kd.viz"
    subprocess.run([sys.executable, "-c", code], cwd=benchmark.ROOT, check=True, timeout=30)


def test_failed_evaluation_keeps_expression():
    result = benchmark._score_regression({"expression": "log(x1)"}, [1, 2], lambda: [1, np.nan])
    assert result["status"] == "error"
    assert result["expression"] == "log(x1)"
    assert "Prediction failed" in result["error"]


def test_evaluator_exception_does_not_mark_algorithm_failure(monkeypatch):
    monkeypatch.setattr(benchmark, "regression_metrics",
                        lambda *args: (_ for _ in ()).throw(RuntimeError("evaluator bug")))
    result = benchmark._score_regression({"expression": "x1", "status": "ok"}, [1], lambda: [1])
    assert result["status"] == "ok"
    assert result["evaluation_status"] == "evaluator_error"


def test_pyoperon_adapter_extracts_named_expression(monkeypatch):
    case = make_case(model="pyoperon", dataset="Koza-2")
    captured = {}

    class Capture:
        model_ = object()

        def fit(self, X, y):
            captured["fit_shape"] = (X.shape, y.shape)

        def get_model_string(self, model, precision, names):
            assert model is self.model_
            captured["format"] = (precision, names)
            return "x1 * x1"

        def predict(self, X):
            return X[:, 0] ** 2

    monkeypatch.setattr(benchmark, "_new_model", lambda *args: Capture())
    problem = {
        "X_train": np.array([[0.0], [1.0], [2.0]]),
        "y_train": np.array([0.0, 1.0, 4.0]),
        "X_test": np.array([[3.0], [4.0]]),
        "y_test": np.array([9.0, 16.0]),
        "variable_names": ["x1"],
        "target": "y",
        "split": "holdout",
        "metadata": {},
        "ground_truth": "x1**2",
    }
    row = benchmark.run_regression(problem, case)

    assert row["test_mse"] == pytest.approx(0)
    assert row["exact_recovery"] == 1
    assert captured == {"fit_shape": ((3, 1), (3,)), "format": (8, ["x1"])}


def test_spr_external_data_never_load_builtin_field(monkeypatch):
    from types import SimpleNamespace

    case = make_case(model="spr", dataset="burgers")
    created = []

    class Capture:
        config_pinn = {}
        config_task = {"dataset": "Burgers2"}

        def make_pinn_model(self):
            assert self.config_task["dataset"] is None
            result = SimpleNamespace()
            created.append(result)
            return result

        def import_dataset(self, *args, **kwargs):
            self.make_pinn_model()

        def train(self, **kwargs):
            self.make_pinn_model()  # Real SPR rebuilds its PINN in train().
            assert self.config_task["dataset"] == "Burgers2"
            return {"expression": "u_t = 1"}

    monkeypatch.setattr(benchmark, "_new_model", lambda *args: Capture())
    benchmark.run_pde(scalar_grid(), case)
    assert len(created) == 2
    assert all(p.pretrain_epoch == case["run_params"]["spr_pretrain_epochs"] for p in created)


@pytest.mark.parametrize("enabled", [False, True])
def test_symbolicgpt_cache_is_scoped_to_case_and_instance(monkeypatch, tmp_path, enabled):
    case = make_case(model="symbolicgpt", dataset="ode_core_damped_oscillator")
    case["model_params"]["reuse_pretraining_within_case"] = enabled
    instances = [object(), object()]
    seen = []

    def regress(problem, case, *, pretrain_cache=None):
        seen.append(pretrain_cache)
        if pretrain_cache is not None:
            pretrain_cache["used"] = True
        return {"expression": "x1"}

    monkeypatch.setattr(benchmark, "_load_instances",
                        lambda case: [("first", instances[0]), ("second", instances[1])])
    monkeypatch.setattr(benchmark, "regression_problems",
                        lambda dataset, case: iter([{"target": "a"}, {"target": "b"}]))
    monkeypatch.setattr(benchmark, "run_regression", regress)
    for index in range(2):
        rows = benchmark.run_case(case, tmp_path / str(index))
        assert len(rows) == 4
        assert all(row["status"] == "ok" for row in rows)
    if enabled:
        assert seen[0] is seen[1]
        assert seen[2] is seen[3]
        assert seen[0] is not seen[2]
        assert seen[0] is not seen[4]
    else:
        assert seen == [None] * 8
