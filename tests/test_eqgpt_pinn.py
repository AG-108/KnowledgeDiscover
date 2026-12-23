"""PINN coefficients, differentiability, data boundaries and fit integration."""
import copy

import numpy as np
import pytest


torch = pytest.importorskip('torch')
from kd.benchmark_deadline import deadline_scope
from kd.model.eqgpt.export import export_pinn_evolution
from kd.model.eqgpt.pinn import (design_matrix, refine_coefficients,
                                 regress_coefficients, structure_groups)
from kd.model.eqgpt.surrogate import NN
from kd.model.eqgpt.terms import calculate_terms
from kd.model.eqgpt.vocab import word2id


def tokens(*words):
    return [word2id[w] for w in words]


class Wave(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.speed = torch.nn.Parameter(torch.tensor(-0.4, dtype=torch.float64))
        self.amplitude = torch.nn.Parameter(torch.tensor(0.8, dtype=torch.float64))

    def forward(self, xt):
        return self.amplitude * torch.sin(xt[:, :1] + self.speed * xt[:, 1:2])


@pytest.mark.parametrize('word', ['u', 'ut', 'ux', 'uxx', 'uxxx', 'u^2', 'ux^2', 'sint', '(uux)x'])
def test_tensor_terms_preserve_values_and_network_graph(word):
    net = Wave()
    x = torch.rand(17, 2, dtype=torch.float64, requires_grad=True)
    old = calculate_terms(word, net, x, ['x', 't'])
    value = calculate_terms(word, net, x, ['x', 't'], as_tensor=True)
    np.testing.assert_array_equal(value.detach().numpy(), old)
    if word != 'sint':
        value.square().sum().backward()
        assert net.amplitude.grad is not None and torch.isfinite(net.amplitude.grad)


def test_refinement_sign_and_final_epoch_coefficient_convention():
    x = torch.rand(31, 2, dtype=torch.float64)
    net = Wave()
    y = torch.sin(x[:, 0] - 0.7 * x[:, 1])
    result = refine_coefficients(net, tokens('ut', '+', 'ux', 'E'), x, y, epochs=1)
    assert result['status'] == 'completed' and result['epochs_completed'] == 1
    assert result['coefficients'] == pytest.approx([-0.4], abs=1e-12)
    assert float(net.speed.detach()) != -0.4
    export = export_pinn_evolution(tokens('ut', '+', 'ux', 'E'), result)
    assert export['rhs_coefficients'] == pytest.approx([-0.4], abs=1e-12)
    assert export['coefficient_source'] == 'pinn_lstsq'


def test_pde_residual_backpropagates_to_surrogate():
    net = Wave()
    x = torch.rand(29, 2, dtype=torch.float64, requires_grad=True)
    matrix = design_matrix(net, x, structure_groups(tokens('ut', '+', 'ux', 'E')))
    (matrix[:, 0] - 0.2 * matrix[:, 1]).square().mean().backward()
    assert abs(float(net.speed.grad)) > 1e-6
    assert abs(float(net.amplitude.grad)) > 1e-6


def test_both_solvers_recover_known_coefficients_and_tls_matches_official_formula():
    rng = np.random.default_rng(35)
    rhs = rng.normal(size=(37, 2))
    a = np.column_stack((rhs @ np.array([-0.7, 0.13]), rhs))
    for solver in ['lstsq', 'tls_svd']:
        coefficients, rank = regress_coefficients(torch.tensor(a), solver)
        np.testing.assert_allclose(coefficients, [-0.7, 0.13], atol=3e-8)
        assert rank == 2 and not coefficients.requires_grad
    a[:, 0] += 0.2 * rng.normal(size=len(a))
    ols, _ = regress_coefficients(torch.tensor(a), 'lstsq')
    tls, _ = regress_coefficients(torch.tensor(a), 'tls_svd')
    _, _, vh = np.linalg.svd(a, full_matrices=False)
    np.testing.assert_allclose(tls, -vh[-1, 1:] / (vh[-1, 0] + 1e-8))
    assert not np.allclose(ols, tls)


def test_actual_adam_refinement_reduces_training_loss_without_changing_input():
    torch.manual_seed(9)
    net = NN(num_hidden_layers=1, neurons_per_layer=8, activation='Sin')
    x = torch.rand(40, 2)
    y = torch.sin(x[:, 0] - x[:, 1])
    old_x, old_y = x.clone(), y.clone()
    weights = copy.deepcopy(net.state_dict())
    result = refine_coefficients(net, tokens('ut', '+', 'ux', 'E'), x, y, epochs=30)
    assert result['epochs_completed'] == 30 and result['rank'] == 1
    assert result['history'][-1]['total_loss'] < result['history'][0]['total_loss']
    assert any(not torch.equal(weights[n], p) for n, p in net.state_dict().items())
    assert torch.equal(x, old_x) and torch.equal(y, old_y)
    assert all(h['total_loss'] == pytest.approx(h['data_loss'] + 0.01*h['pde_loss']) for h in result['history'])


def test_singular_coordinate_division_fails_without_dropping_rows():
    x = torch.rand(13, 2, dtype=torch.float64)
    x[0, 0] = 0
    with pytest.raises(ValueError, match='Nonfinite.*no observations removed'):
        refine_coefficients(Wave(), tokens('ut', '+', 'ux', '/', 'x', 'E'), x, torch.ones(13), epochs=1)


def test_expired_fit_deadline_performs_no_update_or_fabricated_completion():
    net = Wave()
    weights = copy.deepcopy(net.state_dict())
    with deadline_scope(0) as clock:
        result = refine_coefficients(net, tokens('ut', '+', 'ux', 'E'), torch.rand(9, 2), torch.ones(9), epochs=5)
    assert clock.stopped
    assert result['status'] == 'time_limit' and result['epochs_completed'] == 0
    assert result['coefficients'] is None
    assert all(torch.equal(weights[n], p) for n, p in net.state_dict().items())


@pytest.mark.parametrize('words', [('ut', '+', 'E'), ('ut', 'E', 'ux', 'E'), ('ut', '+'), ('ut', '*', 'ux', 'E')])
def test_invalid_or_degenerate_fixed_structure_rejected(words):
    with pytest.raises(ValueError):
        structure_groups(tokens(*words))


def _controlled_fit(monkeypatch, held_out_offset=0, **params):
    """Control GPT/search only; actual surrogate training and PINN still execute."""
    import kd.model.kd_eqgpt as module
    from kd.dataset import GridPDEDataset
    from kd.model.eqgpt.surrogate import random_data
    xt = np.linspace(0.2, 1, 10)
    tt = np.linspace(0, 0.5, 9)
    field = np.sin(xt[:, None] - 0.7*tt[None, :])
    ds = GridPDEDataset(equation_name="pinn_engineering_fixture", pde_data=None,
        domain={"x": (0.2, 1.0), "t": (0.0, 0.5)}, epi=0.0, x=xt, t=tt, usol=field, legacy=True)
    class FixedGPT:
        def step(self, sentence, mask):
            # The explicit adapter has already supplied S,ut,+.
            return (word2id['ux'] if len(sentence) == 3 else word2id['E']), None
    monkeypatch.setattr(module, 'GPT', FixedGPT)
    monkeypatch.setattr(module, 'pretrain_gpt', lambda *a, **kw: None)
    monkeypatch.setattr(module, 'get_train_dataset', lambda *a, **kw: [])
    # Corrupt only the withheld surrogate validation values; never training.
    def split(*args, **kwargs):
        train, val, xtrain, xval = random_data(*args, **kwargs)
        return train, val + held_out_offset, xtrain, xval
    monkeypatch.setattr(module, 'random_data', split)
    model = module.KD_EqGPT(surrogate_layers=1, surrogate_neurons=8,
        surrogate_iters=3, choose=40, choose_validate=10, optimize_epochs=1,
        samples=1, meta_nx=4, meta_nt=4, equation_form='evolution_1d',
        device='cpu', pinn_refine=True, pinn_epochs=3, **params)
    return model.fit(ds, equation_name='engineering_fixture')


def test_model_integration_uses_refined_coefficients_and_never_withheld_values(monkeypatch):
    a = _controlled_fit(monkeypatch)
    b = _controlled_fit(monkeypatch, held_out_offset=1e6)
    assert a.equation_export_status_ == 'pinn_evolution_1d_v1'
    assert a.best_pde_ == b.best_pde_ == 'ut+ux'
    assert a.coefficient_export_ == b.coefficient_export_
    assert a.pinn_refinement_ == b.pinn_refinement_
    assert a.surrogate_coefficient_export_['coefficient_source'] == 'native_reward_surrogate_least_squares'
    assert a.coefficient_export_['coefficient_source'] == 'pinn_lstsq'
    assert a.pinn_refinement_['n_observations'] == 40
    assert a.pinn_refinement_['epochs_completed'] == 3


def test_model_does_not_silently_fallback_to_surrogate_after_pinn_failure(monkeypatch):
    import kd.model.eqgpt.pinn as pinn
    def fail(*args, **kwargs):
        raise ValueError('fixture PINN numerical failure')
    monkeypatch.setattr(pinn, 'refine_coefficients', fail)
    model = _controlled_fit(monkeypatch)
    assert model.surrogate_coefficient_export_ is not None
    assert model.best_expression_ is None and model.coefficient_export_ is None
    assert model.pinn_refinement_['status'] == 'failed'
    assert model.equation_export_status_.startswith('pinn_failed:')


def test_constructor_retains_old_variant_and_validates_new_configuration():
    from kd.model.kd_eqgpt import KD_EqGPT
    assert KD_EqGPT().pinn_refine is False
    for kw in [dict(pinn_epochs=0), dict(pinn_epochs=True), dict(pinn_learning_rate=-1),
               dict(pinn_pde_weight=float('nan')), dict(pinn_coefficient_solver='auto')]:
        with pytest.raises(ValueError):
            KD_EqGPT(**kw)
