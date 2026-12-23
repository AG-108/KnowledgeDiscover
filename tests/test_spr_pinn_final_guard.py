"""Real final PINN loop: high finite loss is valid; undefined residuals never update."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from kd.model.discover import pinn


def model_and_program(tmp_path, monkeypatch, residuals):
    model = object.__new__(pinn.PINN_model)
    model.nn = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.nn.weight.zero_(); model.nn.bias.zero_()
    model.net_u = model.nn
    model.x = [torch.ones(4, 1)]
    model.t = torch.ones(4, 1)
    model.u_train = torch.full((4, 1), 1e6)
    model.x_f, model.t_f = model.x, model.t
    model.x_local, model.t_local = model.x, model.t
    model.extra_gradient = False
    model.pinn_epoch = 2
    model.optimizer = torch.optim.SGD(model.nn.parameters(), lr=1e-12)
    model.writer = SimpleNamespace(add_scalar=lambda *a, **k: None)
    model.cache = {}; model.cur_epoch = 0
    model.pinn_path = str(tmp_path/'pinn_')
    model.lb = 0; model.ub = 1
    model.local_sample = lambda *a: None
    values = iter(residuals)
    monkeypatch.setattr(pinn, 'pinn_loss', lambda *a, **k: torch.tensor(next(values)))
    program = SimpleNamespace(str_expression='synthetic residual', switch_tokens=lambda: None, w=[1.])
    saved = []
    monkeypatch.setattr(torch, 'save', lambda state, path: saved.append((path, {k:v.clone() for k,v in state.items()})))
    return model, program, saved


def test_first_finite_loss_above_old_sentinel_is_checkpointed(tmp_path, monkeypatch):
    model, program, saved = model_and_program(tmp_path, monkeypatch, [0., 0.])
    model.train_pinn([program], last=True, local_sample=False)
    assert model.cur_epoch == 2
    assert any(name.endswith('_best.ckpt') for name, _ in saved)
    assert all(torch.isfinite(v).all() for _, state in saved for v in state.values())
    assert float(torch.mean(model.u_train**2)) > 1e8


@pytest.mark.parametrize('location', ['global', 'local'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite_residual_fails_before_optimizer_or_checkpoint(tmp_path, monkeypatch, location, value):
    residuals = [value] if location == 'global' else [0., value]
    model, program, saved = model_and_program(tmp_path, monkeypatch, residuals)
    initial = {k:v.clone() for k,v in model.nn.state_dict().items()}
    monkeypatch.setattr(model.optimizer, 'step', lambda: pytest.fail('Nonfinite loss reached optimizer'))
    with pytest.raises(FloatingPointError, match='non-finite'):
        model.train_pinn([program], last=True, local_sample=location=='local')
    assert not saved
    assert model.cur_epoch == 0
    for key,value in model.nn.state_dict().items():
        torch.testing.assert_close(value, initial[key])


def test_finite_residual_but_overflowed_total_fails(tmp_path, monkeypatch):
    model, program, saved = model_and_program(tmp_path, monkeypatch, [0.])
    model.u_train.fill_(1e30)
    monkeypatch.setattr(model.optimizer, 'step', lambda: pytest.fail('Overflowed loss reached optimizer'))
    with pytest.raises(FloatingPointError, match='non-finite'):
        model.train_pinn([program], last=True, local_sample=False)
    assert not saved


def test_finite_loss_with_singular_gradient_never_updates(tmp_path, monkeypatch):
    model, program, saved = model_and_program(tmp_path, monkeypatch, [])
    model.u_train.zero_()
    # sqrt(sum(theta**2)) is finite at zero, but its derivative is undefined.
    monkeypatch.setattr(pinn, 'pinn_loss', lambda *a, **k: model.nn.weight.square().sum().sqrt())
    monkeypatch.setattr(model.optimizer, 'step', lambda: pytest.fail('Invalid gradient reached optimizer'))
    with pytest.raises(FloatingPointError, match='gradient is non-finite'):
        model.train_pinn([program], last=True, local_sample=False)
    assert not saved


def test_finite_gradient_but_overflowed_update_never_checkpoints(tmp_path, monkeypatch):
    model, program, saved = model_and_program(tmp_path, monkeypatch, [])
    model.u_train.zero_()
    model.optimizer = torch.optim.SGD(model.nn.parameters(), lr=1e30)
    monkeypatch.setattr(pinn, 'pinn_loss', lambda *a, **k: 1. + model.nn.weight.sum()*1e30)
    with pytest.raises(FloatingPointError, match='parameter is non-finite'):
        model.train_pinn([program], last=True, local_sample=False)
    assert not saved


def test_finite_parameter_but_overflowed_adam_state_never_checkpoints(tmp_path, monkeypatch):
    model, program, saved = model_and_program(tmp_path, monkeypatch, [])
    model.u_train.zero_()
    model.optimizer = torch.optim.Adam(model.nn.parameters(), lr=1e-3)
    monkeypatch.setattr(pinn, 'pinn_loss', lambda *a, **k: 1. + model.nn.weight.sum()*1e30)
    with pytest.raises(FloatingPointError, match='optimizer state is non-finite: exp_avg_sq'):
        model.train_pinn([program], last=True, local_sample=False)
    assert all(torch.isfinite(p).all() for p in model.nn.parameters())
    assert not saved
