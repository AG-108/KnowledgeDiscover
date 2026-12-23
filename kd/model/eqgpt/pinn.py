"""Post-search EqGPT PINN coefficient refinement on training observations only.

Paper: Nature Communications 16, 10255 (2025), Eq.(16), Methods.
Official code: woshixuhao/EqGPT@dc35fc0ac860ff224293f01d2a62204042095127,
code/PINN_optimization.py (Apache-2.0). The paper specifies least squares;
the code uses normalized last-right-singular-vector coefficients instead.
Both are explicit options. This module refines the single best structure,
not the official script's sequential top-three-candidate experiment.
"""
from numbers import Integral
import math

import numpy as np
import torch

from ...benchmark_deadline import current_deadline
from .reward import delete_duplicate
from .terms import calculate_terms
from .vocab import id2word, word2id


SOLVERS = frozenset({'lstsq', 'tls_svd'})


def structure_groups(sentence):
    """Parse a fixed native sentence into additive product/quotient groups."""
    sentence = list(sentence)
    if sentence and sentence[0] == word2id['S']:
        sentence = sentence[1:]
    if (not sentence or len(sentence) % 2 or sentence[-1] != word2id['E']
            or any(not isinstance(t, Integral) or t < 0 or t >= len(id2word) for t in sentence)):
        raise ValueError('Incomplete EqGPT PINN structure')
    for term, operator in zip(sentence[::2], sentence[1::2]):
        if term <= word2id['S'] or operator not in [word2id[w] for w in ['+', '*', '/', 'E']]:
            raise ValueError('Invalid EqGPT PINN term/operator')
    if word2id['E'] in sentence[:-1]:
        raise ValueError('Early end token in EqGPT PINN structure')
    sentence = delete_duplicate(sentence)
    groups, group, operation = [], [], '*'
    for term, operator in zip(sentence[::2], sentence[1::2]):
        group.append((id2word[term], operation))
        word = id2word[operator]
        if word in ['+', 'E']:
            groups.append(group)
            group, operation = [], '*'
        else:
            operation = word
    if len(groups) < 2:
        raise ValueError('EqGPT PINN needs a target and at least one RHS group')
    return groups


def design_matrix(net, coordinates, groups, variables=('x', 't')):
    """Differentiable full fixed structure; never drop nonfinite rows/columns."""
    cache, columns = {}, []
    for group in groups:
        column = torch.ones(len(coordinates), dtype=coordinates.dtype, device=coordinates.device)
        for word, operation in group:
            if word not in cache:
                cache[word] = calculate_terms(word, net, coordinates, list(variables), as_tensor=True).reshape(-1)
            column = column / cache[word] if operation == '/' else column * cache[word]
        columns.append(column)
    design = torch.stack(columns, dim=1)
    if not torch.isfinite(design).all():
        raise ValueError('Nonfinite EqGPT PINN design; no observations removed')
    return design


def regress_coefficients(design, solver='lstsq'):
    """Return detached coefficients for A[:,0] = A[:,1:] @ coefficients."""
    if solver not in SOLVERS:
        raise ValueError('pinn_coefficient_solver must be lstsq or tls_svd')
    values = design.detach().cpu().numpy()
    if not np.isfinite(values).all() or len(values) == 0 or values.shape[1] < 2:
        raise ValueError('Invalid EqGPT PINN coefficient design')
    if solver == 'lstsq':
        coef, _, rank, _ = np.linalg.lstsq(values[:, 1:], values[:, 0], rcond=None)
    else:
        # Exact normalization/sign used by the pinned get_coefficients().
        _, _, vh = np.linalg.svd(values, full_matrices=False)
        if values.shape[0] < values.shape[1]:
            raise ValueError('Official TLS-SVD requires at least as many rows as columns')
        denominator = vh[-1, 0] + 1e-8
        if denominator == 0:
            raise ValueError('Unanchorable EqGPT TLS coefficient vector')
        coef = -vh[-1, 1:] / denominator
        rank = np.linalg.matrix_rank(values[:, 1:])
    if not np.isfinite(coef).all():
        raise ValueError('Nonfinite EqGPT PINN coefficients')
    return torch.as_tensor(coef, dtype=design.dtype, device=design.device), int(rank)


def refine_coefficients(net, sentence, coordinates, observations, *, variables=('x', 't'),
                        epochs=500, learning_rate=1e-3, data_weight=1.0,
                        pde_weight=0.01, coefficient_solver='lstsq'):
    """Warm-start the surrogate; regress coefficients then update its parameters.

    Each epoch uses fixed coefficients (no gradient through regression) and
    differentiable PDE terms. Coefficients returned are those used by the last
    completed epoch, matching the paper/script's final-epoch convention. No
    validation/test observations or reference equation enter this function.
    """
    if not isinstance(epochs, Integral) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError('pinn_epochs must be a positive integer')
    if (not all(math.isfinite(v) for v in [learning_rate, data_weight, pde_weight])
            or learning_rate <= 0 or data_weight <= 0 or pde_weight <= 0):
        raise ValueError('PINN learning rate and loss weights must be finite and positive')
    if coefficient_solver not in SOLVERS:
        raise ValueError('pinn_coefficient_solver must be lstsq or tls_svd')
    groups = structure_groups(sentence)
    parameter = next(net.parameters())
    x = torch.as_tensor(coordinates, dtype=parameter.dtype, device=parameter.device).detach().clone().requires_grad_(True)
    y = torch.as_tensor(observations, dtype=parameter.dtype, device=parameter.device).detach().reshape(-1)
    if (x.ndim != 2 or x.shape[1] != len(variables) or len(x) != len(y) or not len(x)
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError('Invalid EqGPT PINN training observations')
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    history, coefficients, rank = [], None, None
    deadline = current_deadline()
    net.train()
    try:
        for epoch in range(epochs):
            if deadline is not None and deadline.expired():
                deadline.stopped = True
                break
            optimizer.zero_grad(set_to_none=True)
            x.grad = None
            design = design_matrix(net, x, groups, variables)
            trial, trial_rank = regress_coefficients(design, coefficient_solver)
            data_loss = torch.mean((net(x).reshape(-1) - y) ** 2)
            pde_loss = torch.mean((design[:, 1:] @ trial - design[:, 0]) ** 2)
            loss = data_weight * data_loss + pde_weight * pde_loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite EqGPT PINN loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise ValueError('Nonfinite EqGPT PINN gradient')
            # Do not commit an update after the cooperative deadline.
            if deadline is not None and deadline.expired():
                deadline.stopped = True
                break
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError('Nonfinite EqGPT PINN network update')
            coefficients, rank = trial.detach().cpu().numpy().tolist(), trial_rank
            history.append(dict(epoch=epoch + 1, data_loss=float(data_loss.detach()),
                                pde_loss=float(pde_loss.detach()), total_loss=float(loss.detach())))
    finally:
        net.eval()
    return dict(version='eqgpt-pinn-paper-v1', status='completed' if len(history) == epochs else 'time_limit',
                epochs_requested=epochs, epochs_completed=len(history),
                coefficient_solver=coefficient_solver, coefficients=coefficients, rank=rank,
                group_labels=[''.join(('/' if op == '/' else '*' if i else '') + word
                                      for i, (word, op) in enumerate(g)) for g in groups],
                n_observations=len(y), observation_scope='surrogate_training_subset_only',
                data_weight=data_weight, pde_weight=pde_weight, learning_rate=learning_rate,
                coefficient_timing='before_network_update_of_last_completed_epoch',
                history=history, structure_selection='single_best_search_structure',
                upstream_commit='dc35fc0ac860ff224293f01d2a62204042095127')
