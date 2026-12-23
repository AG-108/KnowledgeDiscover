"""Preparation-only regression and leakage tests on small, declared fixtures."""
import copy

import numpy as np
import pytest

from kd.benchmark_hcg import (
    ball_folds, cyt_folds, problems, pyqg_folds, score, solid_folds, split_rows,
)
from kd.benchmark_prior import TEXT, extra_feature, term_values, thresholds
from kd.dataset import GridPDEDataset, ODEDataset
from kd.dataset._base import TabularRegressionDataset
from kd.dataset._closure import ClosureDataset, TARGET
from kd.model.kd_llmsr import KD_LLMSR
from kd.model.kd_pdefind import PDEFindModel
from kd.model.kd_sindy import SINDyModel


def test_llm_no_prior_preface_has_original_bytes():
    expected = ('"""\nFind the mathematical function skeleton that represents dx/dt, given data on x.\n'
                'Representative training observations:\nx=1 -> dx/dt=2\n'
                '"""\n\n\nimport numpy as np\n\n#Initialize parameters\nMAX_NPARAMS = 10\n'
                'params = [1.0]*MAX_NPARAMS\n\n\n')
    for prior in (None, "", TEXT.format("sin(x)")):
        model = KD_LLMSR(prompt_samples=1, prior_text=prior)
        model.variable_names_ = ["x"]
        model._build_preface(np.array([[1.0], [2.0]]), np.array([2.0, 3.0]), "dx/dt")
        reference = expected if not prior else expected.replace(
            "Representative training observations:", prior + "\nRepresentative training observations:")
        assert model._preface_.encode() == reference.encode()


def test_pysr_adapter_back_substitutes_before_metrics(monkeypatch):
    import run_benchmark as runner
    import sympy as sp

    class OnlyPrior:
        def fit(self, X, y, variable_names):
            assert variable_names == ["u", "prior_feature"]
            np.testing.assert_allclose(X[:, -1], np.sin(X[:, 0]))
        def sympy(self):
            return sp.Symbol("prior_feature") * 2
        def predict(self, X):
            return 2 * X[:, -1]

    monkeypatch.setattr(runner, "_new_model", lambda name, params: OnlyPrior())
    X = np.linspace(-1., 1., 10)[:, None]
    y = 2 * np.sin(X[:, 0])
    got = runner.run_regression(dict(X_train=X, y_train=y, X_test=X, y_test=y, metadata={},
                                     target="y", ground_truth="2*sin(u)", variable_names=["u"], split="fixture"),
                                dict(task="sr", dataset="development", model="pysr", model_params={},
                                     prior_intervention={"condition":"correct","targets":{"y":{"term":"sin(u)"}}}))
    assert got["expression"] == "2*sin(u)"
    assert got["test_mse"] == 0 and got["structural_recovery"] == 1


def test_prior_column_validation_and_sindy_addition():
    X = np.linspace(-1., 1., 71)[:, None]
    np.testing.assert_allclose(extra_feature("x**3", ["x"], X)[:,-1], X[:,0]**3)
    with pytest.raises(ValueError):
        term_values("sin(x)+x", {"x":X[:,0]})
    model = SINDyModel(polynomial_degree=2, prior_terms=["x**3"], prior_threshold_scale=.1, debias=True)
    model.fit(X, .08 * X[:,0]**3, ["x"])
    assert model.feature_names_.count("x**3") == 1
    np.testing.assert_allclose(thresholds(model.feature_names_, .2, ["x**3"], .1), [.2,.2,.2,.02])
    np.testing.assert_allclose(model.predict(X), .08*X[:,0]**3, atol=1e-9)
    default = SINDyModel(polynomial_degree=2).fit(X, X[:,0], ["x"])
    empty = SINDyModel(polynomial_degree=2, prior_terms=[]).fit(X, X[:,0], ["x"])
    assert default.best_expression_ == empty.best_expression_ and default.coefficients_.tobytes() == empty.coefficients_.tobytes()


def test_pdefind_adds_term_and_preserves_no_prior():
    x = t = np.linspace(0, 1, 15)
    u = np.sin(x[:,None] - t)
    grid = GridPDEDataset("fixture", None, None, 0, x=x, t=t, usol=u, legacy=True)
    model = PDEFindModel(solver="stridge", prior_terms=["u**4"], prior_threshold_scale=.1)
    model.fit(grid)
    assert model._feature_names.count("u**4") == 1
    native = PDEFindModel(solver="stridge", prior_terms=["u_x*u"])
    native.fit(grid)
    assert native._feature_names.count("u*u_x") == 1 and "u_x*u" not in native._feature_names
    default = PDEFindModel(solver="stridge")
    empty = PDEFindModel(solver="stridge", prior_terms=[])
    default.fit(grid)
    empty.fit(grid)
    assert default._feature_names == empty._feature_names
    assert default._coeffs.tobytes() == empty._coeffs.tobytes()


def test_tabular_folds_are_metadata_only_and_disjoint():
    groups = np.repeat(np.arange(16), 4)
    assert sorted(group for fold in cyt_folds(groups) for group in fold["test_groups"]) == list(range(16))
    assert solid_folds([2, 4, 8], dif=True) == [
        {"id":"highest_rate_extrapolation","test_groups":[8.0],"extrapolation":True}]
    assert len(solid_folds([1,2,4])) == 3
    X = np.column_stack((np.arange(len(groups)), groups))
    y = np.arange(len(groups), dtype=float)
    for fold in cyt_folds(groups):
        train, test = split_rows(groups, fold["test_groups"])
        assert len(train)+len(test)==len(groups) and not set(groups[train]) & set(groups[test])
        case = {"dataset":"cyt_flatplate","hcg_fold":fold}
        original = TabularRegressionDataset("fixture", X.copy(), y.copy(), groups=groups, variable_names=["x","r"])
        original.target_name = "Mut"
        changed = copy.deepcopy(original)
        changed.X[test] += 1e6
        changed.y[test] -= 1e6
        before, = list(problems(original, case))
        after, = list(problems(changed, case))
        for key in ["X_train","y_train"]:
            np.testing.assert_array_equal(before[key], after[key])
    metrics = score(before, lambda X: X[:,0]+1)
    assert metrics["hcg_nmse_ood_status"] == "ok"
    assert metrics["hcg_nmse_ood"] == pytest.approx(1/np.var(before["y_test"]))


def test_balls_keep_both_trajectories_and_derivative_support_local():
    t = np.linspace(0, 1, 9)
    rows = [dict(id=f"b{i}-drop{j}", t=t, state=np.array([i+t, -i-2*t]), params={"mass":i+1.})
            for i in range(9) for j in (1, 2)]
    dataset = ODEDataset("ball_drop", rows, ["h","v"], param_names=["mass"])
    for fold in ball_folds(dataset.trajectories):
        case = {"dataset":"ball_drop","hcg_fold":fold}
        before = list(problems(dataset, case))
        changed = copy.deepcopy(dataset)
        for row in changed.trajectories:
            if row["id"].split("-")[0] in fold["test_groups"]:
                row["state"] += 100*t**2
        after = list(problems(changed, case))
        for left, right in zip(before, after, strict=True):
            assert not set(left["metadata"]["train_balls"]) & set(left["metadata"]["test_balls"])
            for key in ["X_train","y_train"]:
                np.testing.assert_array_equal(left[key], right[key])


def test_pyqg_direction_keeps_test_labels_and_running_stats_out_of_training():
    rng = np.random.default_rng(0)
    axis = np.linspace(0, 1, 9, endpoint=False)
    runs = [dict(time=np.arange(8), x=axis, y=axis, periodic=True,
                 fields={key:rng.normal(size=(8,2,9,9))
                         for key in ("q","streamfunction","u","v",TARGET)}) for _ in range(2)]
    dataset = ClosureDataset(runs,{})
    for fold in pyqg_folds():
        case = dict(dataset="pyqg_subgrid", seed=0, hcg_fold=fold, run_params={})
        before = list(problems(dataset,case))
        changed = copy.deepcopy(dataset)
        for field in changed.runs[fold["test_run"]]["fields"].values():
            field[:] += 1000
        after = list(problems(changed,case))
        for left, right in zip(before,after,strict=True):
            assert left["metadata"]["normalization"] == right["metadata"]["normalization"]
            assert left["metadata"]["normalization"]["fit_role"] == f"run{fold['train_run']}_training_frames_only"
            assert left["metadata"]["sampling"]["test_domain_sample_fraction"] == 1.
            for key in ["X_train","y_train"]:
                np.testing.assert_array_equal(left[key],right[key])


def test_hcg_normal_execution_fits_on_train_only(monkeypatch):
    import run_benchmark as runner

    class HeldoutGuard:
        def fit(self, X, y):
            np.testing.assert_array_equal(X[:, 0], np.arange(4))
            np.testing.assert_array_equal(y, np.arange(4)**2)
            self.best_expression_ = "x**2"
        def predict(self, X):
            return X[:, 0]**2

    monkeypatch.setattr(runner, "_new_model", lambda name, params: HeldoutGuard())
    group = np.repeat([0, 1], 4)
    x = np.arange(8, dtype=float)[:, None]
    dataset = TabularRegressionDataset("fixture", x, x[:,0]**2, groups=group, variable_names=["x"])
    dataset.target_name = "Mut"
    case = dict(dataset="cyt_flatplate", seed=0, hcg_fold={"id":"fold", "test_groups":[1]},
                model="dso", task="sr", model_params={})
    problem, = list(runner._case_problems(dataset, case))
    result = runner.run_regression(problem, case)
    assert result["hcg_nmse_fit"] == result["hcg_nmse_ood"] == 0
    assert result["hcg_nmse_ood_over_fit"] is None
