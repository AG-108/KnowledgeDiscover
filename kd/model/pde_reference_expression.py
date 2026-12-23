"""Evaluate spatial derivative operators using observed values and clean derivative data."""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np


@dataclass(frozen=True)
class Term:
    name: str
    args: tuple[Term, ...] = ()
    constant: float | None = None


DERIVATIVE_ORDERS = {"diff": 1, "diff2": 2, "diff3": 3}


def _multiply(left, right):
    return [sum(left[i] * right[n - i] for i in range(n + 1)) for n in range(len(left))]


def _divide(left, right):
    # Series identity: right * quotient = left. Ordinary division preserves
    # the selected grammars' singularity and nonfinite-candidate behavior.
    quotient = [np.divide(left[0], right[0])]
    for n in range(1, len(left)):
        previous = sum(right[i] * quotient[n - i] for i in range(1, n + 1))
        quotient.append(np.divide(left[n] - previous, right[0]))
    return quotient


def evaluate(term, field, coordinate, spatial):
    """Expand only the derivative orders needed by this term.

    Coefficient zero uses the specified observation data. Higher coefficients
    are reference derivatives divided by their factorial, so a product or
    quotient follows the full chain rule even when its zero-order field is noisy.
    """
    def series(node, order):
        name = node.name
        if name in ("u", "ux"):
            base_order = int(name == "ux")
            values = [spatial["u_x"] if base_order else field]
            for offset in range(1, order + 1):
                key = "u_" + "x" * (base_order + offset)
                values.append(spatial[key] / factorial(offset))
            return values
        if name == "x":
            return [coordinate, *([np.ones_like(coordinate)] + [0] * (order - 1) if order else [])]
        if name == "constant":
            return [node.constant] + [0] * order
        if name in DERIVATIVE_ORDERS:
            if node.args[1].name != "x":
                raise ValueError("Reference differentiation requires the original spatial variable")
            shift = DERIVATIVE_ORDERS[name]
            child = series(node.args[0], order + shift)
            return [child[i + shift] * (factorial(i + shift) // factorial(i))
                    for i in range(order + 1)]
        left = series(node.args[0], order)
        if name == "n2":
            return _multiply(left, left)
        if name == "n3":
            return _multiply(left, _multiply(left, left))
        right = series(node.args[1], order)
        if name == "add":
            return [a + b for a, b in zip(left, right)]
        if name == "sub":
            return [a - b for a, b in zip(left, right)]
        if name == "mul":
            return _multiply(left, right)
        if name == "div":
            return _divide(left, right)
        raise ValueError(f"Unsupported reference expression operator: {name}")

    return series(term, 0)[0]
