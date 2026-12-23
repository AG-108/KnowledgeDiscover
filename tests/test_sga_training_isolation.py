"""Named training blocks must reach the real context without built-in file reads."""
import numpy as np
import pytest

from kd.dataset import GridPDEDataset
from kd.model.kd_sga import KD_SGA
from kd.model.sga.sgapde.config import SolverConfig


class CaptureSolver:
    def __init__(self, config):
        self.config = config

    def run(self, context):
        self.context = context
        return "not a fitted equation: context isolation check", 0.0


@pytest.mark.parametrize("alias", ["burgers", "kdv", "chafee-infante"])
def test_real_context_uses_only_external_temporal_training_block(alias, monkeypatch):
    x = np.linspace(-np.pi, np.pi, 33)
    t = np.linspace(0, 1, 41)
    full = np.sin(x[:, None] - .4*t[None, :]) + .2*np.cos(2*x[:, None]+t[None, :])
    stop = 29
    expected = full[:, :stop].copy()
    # Poison the withheld block before the model is constructed. It is never
    # supplied to the adapter; a built-in-file fallback is independently denied.
    full[:, stop:] = 1e12
    dataset = GridPDEDataset(alias, None, None, 0., x=x, t=t[:stop], usol=expected, legacy=True)

    def forbidden(self, filename):
        pytest.fail(f"Built-in data read during external training: {filename}")

    monkeypatch.setattr(SolverConfig, "_find_data_file", forbidden)
    model = KD_SGA(seed=17, sga_run=1, use_metadata=False, delete_edges=False)
    model.fit_dataset(dataset, problem_name=alias, solver_cls=CaptureSolver)
    np.testing.assert_array_equal(model.config_.u, expected)
    np.testing.assert_array_equal(model.context_.u_origin, expected)
    assert model.context_.u.shape == expected.shape
    assert model.context_.ut.shape == expected.shape
    assert np.isfinite(model.context_.ut).all()
    assert model.config_.right_side == "right_side = ut"
    assert model.config_.right_side_origin == "right_side_origin = ut_origin"
