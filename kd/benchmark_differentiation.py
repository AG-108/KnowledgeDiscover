"""Byte-verified observation views and clean-reference derivative channels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kd.benchmark_noise import array_hash
from kd.benchmark_sampling import ARRAY_KEYS, _grid, load_view, write_view

VERSION = "training-differentiation-v1"
INTERVENTION = "differentiation_intervention"
VIEW_OPTIONS = {"intervention": INTERVENTION, "version": VERSION}
CHANNELS = ("numeric", "exact")
OBSERVATIONS = {"clean": 0.0, "noise5": 0.05}
PDE_METHODS = {"pdefind", "sga", "dscv"}


def configuration(case):
    spec = case[INTERVENTION]
    channel, level = spec["channel"], spec["level"]
    if (channel not in CHANNELS or level not in OBSERVATIONS or
            spec["observation_fraction"] != OBSERVATIONS[level] or case.get("sampling_intervention")):
        raise ValueError("Invalid Differentiation condition")
    return spec


def evidence(case):
    spec = configuration(case)
    return {key: spec[key] for key in (
        "version", "channel", "level", "observation_fraction", "sha256", "test_sha256",
    )}


def write_observation_view(directory, case, level, arrays, metadata, test_keys):
    return write_view(directory, case, level, arrays, metadata, test_keys, version=VERSION)


def exact_ode_labels(dataset, train_ids):
    """Use the generator's RHS on clean interior states in regression row order."""
    from kd.dataset._ode_core import _rhs

    metadata = dataset.generation_metadata
    values = []
    for index in train_ids:
        trajectory = dataset.trajectories[index]
        rhs = _rhs(metadata["system"], {**metadata["parameters"], **trajectory["params"]})
        interior = zip(trajectory["t"][1:-1], trajectory["state"].T[1:-1])
        values.extend(rhs(t, state) for t, state in interior)
    result = np.asarray(values)
    if result.ndim != 2 or result.shape[1] != len(dataset.state_vars) or not np.isfinite(result).all():
        raise ValueError("Invalid clean generator RHS on ODE training states")
    return result


def regression_from_view(directory, case):
    spec = configuration(case)
    arrays, info = load_view(directory, case, **VIEW_OPTIONS)
    for index, descriptor in enumerate(info["problems"]):
        problem = {**descriptor, **{key: arrays[f"{key}_{index}"] for key in ARRAY_KEYS}}
        if spec["channel"] == "exact":
            problem["y_train"] = arrays[f"exact_y_train_{index}"]
        problem["metadata"][INTERVENTION] = evidence(case)
        yield problem


@dataclass(frozen=True)
class PDEDerivatives:
    """Reference derivative arrays indexed by the exact full spatial/time grid."""

    x: np.ndarray
    t: np.ndarray
    values: dict[str, np.ndarray]

    def for_grid(self, x, t):
        x, t = np.asarray(x).reshape(-1), np.asarray(t).reshape(-1)
        if array_hash(self.x) != array_hash(x) or array_hash(self.t) != array_hash(t):
            raise ValueError("Reference derivatives are bound to a different PDE grid")
        shape = (len(x), len(t))
        required = {"u_t", "u_x", "u_xx", "u_xxx"}
        if not required <= self.values.keys() or any(
                a.shape != shape or not np.isfinite(a).all() for a in self.values.values()):
            raise ValueError("Invalid reference derivative shape or values")
        return self.values


def reference_spatial(x, u, boundary, *, max_order=3):
    """Differentiate a uniform periodic FFT or Dirichlet DST-I interpolant."""
    from scipy.fft import dct, dst, fft, fftfreq, idst, ifft

    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    spacing = np.diff(x)
    if (x.ndim != 1 or len(x) < 5 or u.ndim != 2 or u.shape[0] != len(x) or
            not np.isfinite(u).all() or not np.isfinite(x).all() or
            spacing[0] <= 0 or not np.allclose(spacing, spacing[0], rtol=1e-8, atol=0)):
        raise ValueError("PDE reference derivatives require a finite uniform scalar grid")
    if not isinstance(max_order, int) or max_order < 3:
        raise ValueError("The PDE channel requires at least three spatial derivative orders")
    derivatives = {}
    orders = range(1, max_order + 1)
    if boundary == "periodic":
        modes = 2 * np.pi * fftfreq(len(x), spacing[0])
        spectrum = fft(u, axis=0)
        for order in orders:
            multiplier = (1j * modes) ** order
            if order % 2 and len(x) % 2 == 0:
                # The real trigonometric interpolant has a cosine Nyquist mode.
                multiplier[len(x) // 2] = 0
            derivatives["u_" + "x" * order] = ifft(multiplier[:, None] * spectrum, axis=0).real
    elif boundary == "dirichlet_zero":
        scale = max(1.0, float(np.max(np.abs(u))))
        if np.max(np.abs(u[[0, -1]])) > 1e-8 * scale:
            raise ValueError("DST-I requires observed homogeneous Dirichlet endpoints")
        frequencies = np.pi * np.arange(1, len(x) - 1) / (x[-1] - x[0])
        spectrum = dst(u[1:-1], type=1, axis=0)
        for order in orders:
            values = np.zeros_like(u)
            signed = (-1) ** (order // 2) * frequencies**order
            if order % 2:
                values[1:-1] = signed[:, None] * spectrum / (2 * (len(x) - 1))
                values = dct(values, type=1, axis=0)
            else:
                values[1:-1] = idst(signed[:, None] * spectrum, type=1, axis=0)
            derivatives["u_" + "x" * order] = values
    else:
        raise ValueError(f"Unsupported PDE reference boundary: {boundary}")
    return derivatives


def reference_pde(dataset, boundary, rhs, *, max_order=3):
    """Evaluate the registered RHS on the clean field and spectral derivatives."""
    import sympy as sp

    u = np.asarray(dataset.usol, dtype=float)
    spatial = reference_spatial(dataset.x, u, boundary, max_order=max_order)
    inputs = {"u": u, **spatial}
    symbols = {key: sp.Symbol(key) for key in inputs}
    expression = sp.sympify(rhs, locals=symbols)
    names = sorted(expression.free_symbols, key=str)
    target = sp.lambdify(names, expression, modules="numpy")(*(inputs[str(name)] for name in names))
    target = np.broadcast_to(target, u.shape).copy()
    result = PDEDerivatives(np.asarray(dataset.x), np.asarray(dataset.t), {**spatial, "u_t": target})
    result.for_grid(dataset.x, dataset.t)
    return result


def pde_from_view(directory, case):
    """Expose the observed training block and the common clean holdout."""
    spec = configuration(case)
    arrays, info = load_view(directory, case, **VIEW_OPTIONS)
    train = _grid(info, arrays["x"], arrays["train_t"], arrays["train_u"])
    test = _grid(info, arrays["x"], arrays["test_t"], arrays["test_u"])
    train_derivatives = None
    if spec["channel"] == "exact":
        train_derivatives = PDEDerivatives(train.x, train.t, {
            key.removeprefix("train_ref_"): value
            for key, value in arrays.items() if key.startswith("train_ref_")
        })
    test_derivatives = PDEDerivatives(test.x, test.t, {
        key.removeprefix("test_ref_"): value
        for key, value in arrays.items() if key.startswith("test_ref_")
    })
    return train, test, info["split_index"], train_derivatives, test_derivatives
