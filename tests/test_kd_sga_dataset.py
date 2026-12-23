import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from kd.dataset import load_pde_grid
from kd.model.kd_sga import KD_SGA


class DummyContext:
    def __init__(self, config):
        self.config = config


class DummySolver:
    def __init__(self, config):
        self.config = config

    def run(self, context):
        # Confirm that the fitted context retains its configuration.
        assert context.config is self.config
        return "u_t = 0", 0.0


def test_fit_dataset_uses_adapter():
    dataset = load_pde_grid("chafee-infante")

    model = KD_SGA(sga_run=1, depth=1, width=1)
    result = model.fit_dataset(
        dataset,
        context_cls=DummyContext,
        solver_cls=DummySolver,
    )

    assert result is model
    assert model.dataset_ is dataset

    np.testing.assert_allclose(model.config_.u_data, dataset.usol)
    np.testing.assert_allclose(model.config_.x_data, dataset.x)
    np.testing.assert_allclose(model.config_.t_data, dataset.t)

    assert model.best_pde_ == "u_t = 0"
    assert model.best_score_ == 0.0
    assert isinstance(model.context_, DummyContext)


def test_fit_dataset_accepts_nonpreset_grid_dataset():
    dataset = load_pde_grid("fisher")

    model = KD_SGA(sga_run=1, depth=1, width=1)
    result = model.fit_dataset(
        dataset,
        context_cls=DummyContext,
        solver_cls=DummySolver,
    )

    assert result is model
    assert model.config_.problem_name == "fisher"
    np.testing.assert_allclose(model.config_.u_data, dataset.usol)
    assert model.config_.right_side == "right_side = ut"
    assert model.config_.left_side == "left_side = ut"


def test_fit_dataset_requires_pdedataset():
    model = KD_SGA()
    with pytest.raises(TypeError):
        model.fit_dataset("not-a-dataset", context_cls=DummyContext, solver_cls=DummySolver)


def test_protected_division_does_not_change_shared_leaves():
    from kd.model.sga.sgapde.config import SolverConfig

    denominator = np.array([0., 2.])
    protected = SolverConfig.divide(np.ones(2), denominator)
    np.testing.assert_array_equal(denominator, [0., 2.])
    assert np.isfinite(protected).all()
    strict = SolverConfig.strict_divide(np.ones(2), denominator)
    assert np.isinf(strict[0]) and strict[1] == .5


def test_sga_zero_library_column_does_not_abort_stridge():
    from kd.model.sga.sgapde.PDE_find import STRidge

    x = np.linspace(-1, 1, 31)
    design = np.column_stack([np.zeros_like(x), x])
    weights = STRidge(design, (2*x)[:, None], 0., 10, .001, normalize=2)
    assert np.isfinite(weights).all()
    np.testing.assert_allclose(weights[:, 0], [0., 2.], atol=1e-12)


def test_strict_division_mode_reaches_native_solver():
    model = KD_SGA(division_mode="strict", sga_run=1)
    model.fit_dataset(load_pde_grid("fisher"), context_cls=DummyContext, solver_cls=DummySolver)
    assert model.config_.division_mode == "strict"


def test_sga_rejects_one_failed_regression_without_aborting_population(monkeypatch):
    from types import SimpleNamespace
    from kd.model.sga.sgapde import pde

    values = np.arange(1., 13.).reshape(4, 3)
    leaf = SimpleNamespace(child_num=0, cache=values.copy(), var=values.copy())
    equation = SimpleNamespace(elements=[SimpleNamespace(tree=[[leaf]])], W=1)
    context = SimpleNamespace(u=values, default_terms=np.ones((12, 1)), ut=values,
                              n=4, m=3, config=SimpleNamespace(aic_ratio=1))
    def fail_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("fixture failed candidate")
    monkeypatch.setattr(pde, "Train", fail_svd)
    loss, coefficients = pde.evaluate_mse(equation, context)
    assert loss == np.inf and context.numerical_rejections == 1
    assert coefficients.shape == (2, 1)


@pytest.mark.parametrize("problem_name", ["burgers", "kdv", "chafee-infante"])
def test_named_dataset_uses_only_supplied_training_block(monkeypatch, problem_name):
    from kd.dataset import GridPDEDataset
    from kd.model.sga.sgapde.config import SolverConfig

    def forbidden_load(self, filename):
        pytest.fail(f"Dataset mode read built-in full-field data: {filename}")

    monkeypatch.setattr(SolverConfig, "_find_data_file", forbidden_load)
    x, t = np.linspace(-1, 1, 13), np.linspace(0, .2, 11)
    field = x[:, None]**2 + t[None, :]
    dataset = GridPDEDataset(problem_name, None, None, 0., x=x, t=t, usol=field, legacy=True)
    model = KD_SGA(sga_run=1).fit_dataset(
        dataset, problem_name=problem_name,
        context_cls=DummyContext, solver_cls=DummySolver,
    )
    np.testing.assert_array_equal(model.config_.u, field)
    np.testing.assert_array_equal(model.config_.x, x)
    np.testing.assert_array_equal(model.config_.t, t)
    assert model.config_.right_side == "right_side = ut"
