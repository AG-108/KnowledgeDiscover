"""Sparse identification models used by the unified ODE/PDE benchmark.

``SINDyModel`` is a small NumPy implementation of the classic sequentially
thresholded least-squares algorithm. ``PySINDyModel`` uses PySINDy's feature
library and SR3 optimizer. Keeping both behind the same regression interface
lets the benchmark feed precomputed time or spatial derivatives to either
implementation without changing its train/test split.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np


def _validate_training_data(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be a two-dimensional array aligned with y")
    if len(X) < 2 or X.shape[1] < 1:
        raise ValueError("SINDy needs at least two samples and one input feature")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("SINDy does not accept NaN or infinite values")
    return X, y


def _polynomial_library(X, variable_names, degree, include_bias):
    """Build deterministic monomials without depending on scikit-learn."""
    columns = []
    names = []
    if include_bias:
        columns.append(np.ones(len(X)))
        names.append("1")
    for order in range(1, degree + 1):
        for indices in combinations_with_replacement(range(X.shape[1]), order):
            columns.append(np.prod(X[:, indices], axis=1))
            powers = {index: indices.count(index) for index in set(indices)}
            factors = [
                variable_names[index] if power == 1 else f"{variable_names[index]}**{power}"
                for index, power in sorted(powers.items())
            ]
            names.append("*".join(factors))
    return np.column_stack(columns), names


def _format_expression(feature_names, coefficients, tolerance=1e-12):
    terms = []
    for name, coefficient in zip(feature_names, coefficients):
        if abs(coefficient) <= tolerance:
            continue
        if name == "1":
            terms.append(f"({coefficient:.12g})")
        else:
            terms.append(f"({coefficient:.12g})*({name})")
    return " + ".join(terms) if terms else "0"


def _tabular_library(X, names, degree, bias, kind, shifts_by_variable=None):
    """Build a declared ODE library and retain denominator-family boundaries."""
    theta, labels = _polynomial_library(X, names, degree, bias)
    columns = list(theta.T)
    if kind not in {"polynomial", "poly_trig", "poly_trig_division", "poly_trig_rational"}:
        raise ValueError("Unknown tabular feature_library")
    if kind != "polynomial":
        for j, name in enumerate(names):
            columns.extend((np.sin(X[:, j]), np.cos(X[:, j])))
            labels.extend((f"sin({name})", f"cos({name})"))
    denominator_families = []
    if kind in {"poly_trig_division", "poly_trig_rational"}:
        for j, name in enumerate(names):
            shifts = (0.0,)
            if kind == "poly_trig_rational":
                shifts += tuple((shifts_by_variable or [])[j])
            for shift in shifts:
                denominator = X[:, j] + shift
                denominator_label = name if shift == 0 else f"({name}+{shift:.8g})"
                indices = []
                with np.errstate(divide="ignore", invalid="ignore"):
                    for i, numerator in enumerate(names):
                        if i == j and shift == 0:  # x/x is already the bias term.
                            continue
                        indices.append(len(columns))
                        columns.append(X[:, i] / denominator)
                        labels.append(f"{numerator}/{denominator_label}")
                    indices.append(len(columns))
                    columns.append(1 / denominator)
                    labels.append(f"1/{denominator_label}")
                denominator_families.append((j, float(shift), indices, denominator_label))
    return np.column_stack(columns), labels, denominator_families


def _fit_tabular_library(model, X, names):
    shifts_by_variable = []
    if model.feature_library == "poly_trig_rational":
        for j in range(X.shape[1]):
            scale = float(np.median(np.abs(X[:, j])))
            if not np.isfinite(scale) or scale <= np.finfo(float).eps:
                scale = float(np.std(X[:, j]))
            shifts_by_variable.append(tuple(scale * fraction for fraction in model.rational_shift_scales)
                                       if scale > np.finfo(float).eps else ())
    theta, labels, denominator_families = _tabular_library(
        X, names, model.polynomial_degree, model.include_bias,
        model.feature_library, shifts_by_variable,
    )
    allowed = np.isfinite(theta).all(axis=0)
    excluded = tuple(getattr(model, "exclude_terms", ()) or ())
    if excluded:
        # Beyond-Library ablation: every requested label must exist, so the
        # ablation can never silently become a no-op.
        missing = sorted(set(excluded) - set(labels))
        if missing:
            raise ValueError(f"excluded library terms are not in the declared library: {missing}")
        allowed &= np.array([label not in excluded for label in labels])
    # Exclude an entire denominator family when training inputs approach its pole.
    # Keep every observation row and never inspect held-out values to choose terms.
    for j, shift, indices, _ in denominator_families:
        denominator = X[:, j] + shift
        tolerance = 1e-8 * max(1.0, float(np.max(np.abs(X[:, j]))), abs(shift))
        if (float(np.min(denominator)) <= tolerance
                and float(np.max(denominator)) >= -tolerance):
            allowed[indices] = False
    model.library_mask_ = allowed
    model.excluded_features_ = [label for label, keep in zip(labels, allowed) if not keep]
    active_labels = [label for label, keep in zip(labels, allowed) if keep]
    model.added_prior_terms_ = ()
    selected = theta[:, allowed]
    # PySINDy shares the tabular library but has no prior intervention.
    prior_terms = getattr(model, "prior_terms", ())
    if prior_terms:
        from kd.benchmark_prior import term_expression, term_values

        known = {term_expression(label, names): label for label in active_labels if label != "1"}
        columns, additional, preferred = [], [], []
        for term in prior_terms:
            parsed = term_expression(term, names)
            label = known.get(parsed)
            if label is None:
                label = str(parsed)
                if label in model.excluded_features_ or label in excluded:
                    raise ValueError(f"Prior term conflicts with training exclusion: {label}")
                columns.append(term_values(label, dict(zip(names, X.T, strict=True))))
                known[parsed] = label
                additional.append(label)
            preferred.append(label)
        model.added_prior_terms_ = tuple(additional)
        model.resolved_prior_terms_ = tuple(preferred)
        if columns:
            selected = np.column_stack((selected, *columns))
            active_labels.extend(additional)
    model.input_names_ = names
    model.rational_shifts_ = shifts_by_variable
    model.n_library_rows_ = len(X)
    return selected, active_labels


def _predict_tabular_library(model, X):
    theta, _, _ = _tabular_library(X, model.input_names_, model.polynomial_degree,
        model.include_bias, model.feature_library, model.rational_shifts_)
    selected = theta[:, model.library_mask_]
    if getattr(model, "added_prior_terms_", ()):
        from kd.benchmark_prior import term_values

        variables = dict(zip(model.input_names_, X.T, strict=True))
        selected = np.column_stack((selected, *(term_values(term, variables)
                                                for term in model.added_prior_terms_)))
    return selected


class SINDyModel:
    """Classic SINDy with a polynomial library and STLSQ sparse regression."""

    def __init__(
        self,
        polynomial_degree=2,
        include_bias=True,
        threshold=0.05,
        alpha=1e-6,
        max_iter=20,
        normalize_columns=True,
        feature_library="polynomial",
        rational_shift_scales=(0.25, 0.5, 1.0, 2.0),
        library_kind=None,
        coordinate_terms=False,
        stencil=7,
        debias=False,
        normalize_target=False,
        exclude_terms=None,
        prior_terms=None,
        prior_threshold_scale=0.1,
    ):
        if polynomial_degree < 1:
            raise ValueError("polynomial_degree must be at least one")
        if threshold < 0 or alpha < 0 or max_iter < 1:
            raise ValueError("threshold and alpha must be non-negative; max_iter must be positive")
        self.polynomial_degree = int(polynomial_degree)
        self.include_bias = bool(include_bias)
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.normalize_columns = bool(normalize_columns)
        self.feature_library = feature_library
        self.rational_shift_scales = tuple(float(s) for s in rational_shift_scales)
        if any(not np.isfinite(s) or s <= 0 for s in self.rational_shift_scales):
            raise ValueError("rational_shift_scales must contain positive finite fractions")
        self.library_kind, self.coordinate_terms = library_kind, coordinate_terms
        self.stencil, self.debias = stencil, debias
        self.normalize_target = normalize_target
        self.exclude_terms = tuple(exclude_terms or ())
        self.prior_terms = tuple(prior_terms or ())
        self.prior_threshold_scale = prior_threshold_scale

    def fit_dataset(self, dataset):
        from kd.model.pde_library import grid_problem, normalized_stlsq
        theta, y, names = grid_problem(dataset, self.library_kind or "compact",
                                      self.coordinate_terms, self.stencil,
                                      **({"exclude": self.exclude_terms} if self.exclude_terms else {}))
        self.coefficients_ = normalized_stlsq(theta, y, self.threshold, self.alpha, self.max_iter)
        self.feature_names_ = names
        self.best_expression_ = _format_expression(names, self.coefficients_)
        self.n_train_ = len(y)
        return self

    def fit(self, X, y, variable_names=None):
        X, y = _validate_training_data(X, y)
        names = list(variable_names or [f"x{i + 1}" for i in range(X.shape[1])])
        if len(names) != X.shape[1]:
            raise ValueError("variable_names must match the number of input columns")
        theta, feature_names = _fit_tabular_library(self, X, names)
        target_scale = max(np.linalg.norm(y), np.finfo(float).tiny) if self.normalize_target else 1.0
        y = y / target_scale
        scales = (
            np.linalg.norm(theta, axis=0) if self.normalize_columns else np.ones(theta.shape[1])
        )
        scales[scales == 0] = 1.0
        normalized = theta / scales
        gram = normalized.T @ normalized
        ridge = self.alpha * np.eye(normalized.shape[1])
        coefficients = np.linalg.solve(gram + ridge, normalized.T @ y)
        active = np.ones(len(coefficients), dtype=bool)
        self.stop_reason_ = "budget_exhausted"
        threshold = self.threshold
        if self.prior_terms:
            from kd.benchmark_prior import thresholds

            threshold = thresholds(feature_names, threshold, self.resolved_prior_terms_, self.prior_threshold_scale)
        for _ in range(self.max_iter):
            next_active = np.abs(coefficients) >= threshold
            if np.array_equal(next_active, active):
                self.stop_reason_ = "converged"
                break
            active = next_active
            coefficients[~active] = 0.0
            if not active.any():
                self.stop_reason_ = "converged"
                break
            reduced = normalized[:, active]
            coefficients[active] = np.linalg.solve(
                reduced.T @ reduced + self.alpha * np.eye(active.sum()), reduced.T @ y
            )
        if self.debias and active.any():
            coefficients[active] = np.linalg.lstsq(normalized[:, active], y, rcond=None)[0]
        self.coefficients_ = coefficients * target_scale / scales
        self.feature_names_ = feature_names
        self.best_expression_ = _format_expression(feature_names, self.coefficients_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "coefficients_"):
            raise RuntimeError("fit must be called before predict")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incompatible feature shape")
        theta = _predict_tabular_library(self, X)
        return theta @ self.coefficients_


class PySINDyModel:
    """PySINDy polynomial features with SR3 sparse optimization."""

    def __init__(
        self,
        polynomial_degree=2,
        include_bias=True,
        reg_weight_lam=0.005,
        regularizer="L0",
        relax_coeff_nu=1.0,
        tolerance=1e-5,
        max_iter=30,
        normalize_columns=True,
        library_kind=None,
        coordinate_terms=False,
        stencil=7,
        debias=True,
        feature_library="polynomial",
        normalize_target=False,
        rational_shift_scales=(0.25, 0.5, 1.0, 2.0),
    ):
        self.polynomial_degree = int(polynomial_degree)
        self.include_bias = bool(include_bias)
        self.reg_weight_lam = float(reg_weight_lam)
        self.regularizer = regularizer
        self.relax_coeff_nu = float(relax_coeff_nu)
        self.tolerance = float(tolerance)
        self.max_iter = int(max_iter)
        self.normalize_columns = bool(normalize_columns)
        self.library_kind = library_kind
        self.coordinate_terms = coordinate_terms
        self.stencil = stencil
        self.debias = debias
        self.feature_library = feature_library
        self.rational_shift_scales = tuple(float(s) for s in rational_shift_scales)
        if any(not np.isfinite(s) or s <= 0 for s in self.rational_shift_scales):
            raise ValueError("rational_shift_scales must contain positive finite fractions")
        self.normalize_target = normalize_target

    def fit_dataset(self, dataset):
        import pysindy as ps
        from kd.model.pde_library import grid_problem

        theta, y, names = grid_problem(
            dataset, self.library_kind or "compact", self.coordinate_terms, self.stencil
        )
        scales = np.linalg.norm(theta, axis=0)
        safe = np.where(scales > np.finfo(float).eps, scales, 1.0)
        scale_y = max(np.linalg.norm(y), np.finfo(float).tiny)
        design = theta / safe
        optimizer = ps.SR3(
            reg_weight_lam=self.reg_weight_lam, regularizer=self.regularizer,
            relax_coeff_nu=self.relax_coeff_nu, tol=self.tolerance,
            max_iter=self.max_iter, normalize_columns=False, unbias=False,
        )
        optimizer.fit(design, y[:, None] / scale_y)
        coefficients = np.asarray(optimizer.coef_[0], dtype=float)
        active = (coefficients != 0) & (scales > np.finfo(float).eps)
        coefficients[~active] = 0
        if self.debias and active.any():
            coefficients[active] = np.linalg.lstsq(design[:, active], y / scale_y, rcond=None)[0]
        self.coefficients_ = coefficients * scale_y / safe
        self.feature_names_ = names
        self.best_expression_ = _format_expression(names, self.coefficients_)
        self.n_train_ = len(y)
        return self

    def fit(self, X, y, variable_names=None):
        import pysindy as ps

        X, y = _validate_training_data(X, y)
        names = list(variable_names or [f"x{i + 1}" for i in range(X.shape[1])])
        if len(names) != X.shape[1]:
            raise ValueError("variable_names must match the number of input columns")
        theta, feature_names = _fit_tabular_library(self, X, names)
        target_scale = max(np.linalg.norm(y), np.finfo(float).tiny) if self.normalize_target else 1.0
        optimizer = ps.SR3(
            reg_weight_lam=self.reg_weight_lam,
            regularizer=self.regularizer,
            relax_coeff_nu=self.relax_coeff_nu,
            tol=self.tolerance,
            max_iter=self.max_iter,
            normalize_columns=self.normalize_columns,
            unbias=False,
        )
        optimizer.fit(theta, y[:, None] / target_scale)
        self.coefficients_ = np.asarray(optimizer.coef_[0], dtype=float) * target_scale
        if self.debias:
            active = self.coefficients_ != 0
            if active.any():
                self.coefficients_[active] = np.linalg.lstsq(theta[:, active], y, rcond=None)[0]
        self.feature_names_ = feature_names
        self.best_expression_ = _format_expression(self.feature_names_, self.coefficients_)
        self.n_features_in_ = X.shape[1]
        self._optimizer = optimizer
        return self

    def predict(self, X):
        if not hasattr(self, "library_mask_"):
            raise RuntimeError("fit must be called before predict")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X has an incompatible feature shape")
        return _predict_tabular_library(self, X) @ self.coefficients_


__all__ = ["PySINDyModel", "SINDyModel"]
