"""Fixed-parameter prediction for the DISCOVER STRidge regression bridge.

This snapshot never calls Program.execute/evaluate_terms: those routines can
refit coefficients, remove terms, and modify the selected training program.
"""
import copy

import numpy as np


class FrozenRegressionPredictor:
    """Copy a selected training program; evaluate its native tokens on X only."""

    def __init__(self, program, variable_names):
        task = program.task
        if task.task_type != "symbolic_regression":
            raise ValueError("Fixed regression prediction requires a regression task")
        if type(program.const_optimizer).__name__ != "Dummy":
            raise ValueError("Only DISCOVER's STRidge/dummy constant optimizer is qualified")
        if getattr(program, "cached_terms", None):
            raise ValueError("Cached extra terms are not supported by regression prediction")
        self.variable_names = tuple(variable_names)
        if not self.variable_names or len(set(self.variable_names)) != len(self.variable_names):
            raise ValueError("Regression variables must have unique names")
        self.terms = copy.deepcopy(program.STRidge.terms_token)
        self.coefficients = np.asarray(program.w, dtype=float).reshape(-1).copy()
        self.configured_intercept = bool(program.STRidge.add_const)
        # Native STRidge can drop a fitted near-zero intercept without changing
        # its add_const flag. The returned coefficient vector is authoritative.
        self.add_const = self.configured_intercept and len(self.coefficients) == len(self.terms) + 1
        if not self.terms or len(self.coefficients) != len(self.terms) + int(self.add_const):
            raise ValueError("Training coefficients do not match selected terms/intercept")
        if not np.isfinite(self.coefficients).all():
            raise ValueError("Nonfinite training coefficients")
        self.coefficients.setflags(write=False)
        self.y_mean = float(task.y_mean) if task.normalize_y else 0.0
        self.y_std = float(task.y_std) if task.normalize_y else 1.0
        if not np.isfinite([self.y_mean, self.y_std]).all() or self.y_std <= 0:
            raise ValueError("Invalid training target normalization")
        self.protected = bool(task.protected)
        self.expression_error = None
        try:
            self.expression = self._expression()
        except (ValueError, TypeError) as exc:
            self.expression = None
            self.expression_error = str(exc)

    @staticmethod
    def _walk(tokens, visit):
        position = 0

        def node():
            nonlocal position
            if position >= len(tokens):
                raise ValueError("Incomplete selected traversal")
            token = tokens[position]
            position += 1
            return visit(token, [node() for _ in range(token.arity)])

        value = node()
        if position != len(tokens):
            raise ValueError("Trailing tokens in selected traversal")
        return value

    def _variable(self, token):
        if token.input_var is not None:
            index = token.input_var
        elif token.state_var is not None:
            # The SR training bridge exposes u1 as the first feature only.
            if token.state_var != 0:
                raise ValueError("Unknown regression state token")
            index = 0
        else:
            return None
        if not 0 <= index < len(self.variable_names):
            raise ValueError("Selected input token exceeds declared features")
        return index

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.variable_names) or not np.isfinite(X).all():
            raise ValueError("Prediction requires finite, aligned regression features")

        def evaluate(token, args):
            index = self._variable(token)
            if index is not None:
                return X[:, index]
            if "diff" in token.name.lower() or "lap" in token.name.lower() or token.name.endswith("_t"):
                raise ValueError("PDE derivative tokens are not regression predictors")
            return token(*args)

        with np.errstate(all="ignore"):
            columns = []
            for term in self.terms:
                value = np.asarray(self._walk(term, evaluate), dtype=float)
                if value.size == 1:
                    value = np.full(len(X), float(value.reshape(-1)[0]))
                if value.shape != (len(X),):
                    raise ValueError("Selected term returned an incompatible shape")
                columns.append(value)
            if self.add_const:
                columns.append(np.ones(len(X)))
            # Preserve NaN/Inf for the shared scorer's full-domain coverage check.
            return (np.column_stack(columns) @ self.coefficients) * self.y_std + self.y_mean

    def _expression(self):
        import sympy as sp

        if self.protected:
            raise ValueError("Protected native arithmetic has no qualified strict-symbolic export")
        operators = {
            "add": lambda a, b: a+b, "sub": lambda a, b: a-b,
            "mul": lambda a, b: a*b, "div": lambda a, b: a/b,
            "pow": lambda a, b: a**b, "n2": lambda a: a**2,
            "n3": lambda a: a**3, "n4": lambda a: a**4,
            "neg": lambda a: -a, "inv": lambda a: 1/a,
            "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
            "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
            "abs": sp.Abs, "tanh": sp.tanh,
        }

        def convert(token, args):
            index = self._variable(token)
            if index is not None:
                return sp.Symbol(self.variable_names[index])
            if token.arity == 0:
                value = np.asarray(token(), dtype=float)
                if value.size == 1 and np.isfinite(value).all():
                    return sp.Float(float(value.reshape(-1)[0]), 17)
            if token.name in operators:
                return operators[token.name](*args)
            raise ValueError(f"Unsupported symbolic export token: {token.name}")

        expression = sum(sp.Float(float(w), 17) * self._walk(term, convert)
                         for w, term in zip(self.coefficients, self.terms))
        if self.add_const:
            expression += sp.Float(float(self.coefficients[-1]), 17)
        return str(expression * sp.Float(self.y_std, 17) + sp.Float(self.y_mean, 17))

    def provenance(self):
        return dict(implementation="discover-fixed-regression-v1", coefficient_source="selected_training_program",
                    grammar_adaptation="PDE state-variable requirement disabled only for symbolic_regression",
                    coefficients=self.coefficients.tolist(), intercept_included=self.add_const,
                    configured_intercept=self.configured_intercept,
                    variable_names=list(self.variable_names), native_terms=[[repr(t) for t in term] for term in self.terms],
                    target_mean=self.y_mean, target_scale=self.y_std, protected=self.protected,
                    prediction_uses_test_labels=False, symbolic_export_error=self.expression_error)
