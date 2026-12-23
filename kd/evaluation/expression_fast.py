"""Bounded expression diagnostics, without SymPy or general identity proving.

Numerical agreement on deterministic probes is deliberately an approximate
metric. It never populates the strict algebraic-equivalence field.
"""
from __future__ import annotations

import ast
from collections import Counter
import math
import re
import time

import numpy as np

PROTOCOL = "expression-fast-v4.1"
LEGACY_PROTOCOL = "expression-fast-v4"
STRUCTURE_VERSION = "bounded-support-1.0"
COEFFICIENT_VERSION = "bounded-coefficients-1.0"
LIMITS = dict(characters=65536, nodes=1024, depth=64, terms=128, work=20000,
              expanded_power=8, variables=64, probes=384, minimum_common=64)
_UNARY = dict(sin=np.sin, cos=np.cos, tan=np.tan, exp=np.exp, log=np.log,
              sqrt=np.sqrt, abs=np.abs, tanh=np.tanh, sinh=np.sinh, cosh=np.cosh,
              asin=np.arcsin, acos=np.arccos, atan=np.arctan)
FUNCTIONS = dict(_UNARY, min=np.minimum, max=np.maximum)
ARITY = dict(add=2, sub=2, mul=2, div=2, pow=2, neg=1, inv=1,
             n2=1, n3=1, n4=1, expneg=1, **{k: 1 for k in _UNARY})
EXTENDED_ARITY = dict(ARITY, min=2, max=2)
FUNCTION_ALIASES = {
    "ln": "log", "square": "n2", "power": "pow", "minimum": "min", "maximum": "max",
    "arctan": "atan", "arcsin": "asin", "arccos": "acos",
}


def variable_aliases(names):
    """Resolve exporter positions, giving declared column names precedence."""
    aliases = {name: name for name in names}
    for i, name in enumerate(names):
        aliases.setdefault(f"X{i}", name)
        aliases.setdefault(f"x_{i}", name)
        aliases.setdefault(f"x{i + 1}", name)
    if len(names) == 1:
        aliases.setdefault("x", names[0])
    return aliases


class BoundedExpressionError(ValueError):
    pass


class Budget:
    def __init__(self):
        self.used = 0

    def tick(self, count=1):
        self.used += count
        if self.used > LIMITS["work"]:
            raise BoundedExpressionError("symbolic_work_limit")


def _number(value):
    value = float(value)
    if not math.isfinite(value) or abs(value) > 1e100:
        raise BoundedExpressionError("nonfinite_or_large_constant")
    return ("number", value)


def _operation(name, args):
    if all(arg[0] == "number" for arg in args):
        values = [arg[1] for arg in args]
        if name == "neg": return _number(-values[0])
        if name == "add": return _number(sum(values))
        if name == "sub": return _number(values[0]-values[1])
        if name == "mul": return _number(math.prod(values))
        if name == "div" and values[1] != 0: return _number(values[0]/values[1])
    if name == "add": return ("add", *args)
    if name == "sub": return ("add", args[0], ("mul", _number(-1), args[1]))
    if name == "mul": return ("mul", *args)
    if name == "div": return ("mul", args[0], ("pow", args[1], _number(-1)))
    if name == "pow": return ("pow", *args)
    if name == "neg": return ("mul", _number(-1), args[0])
    if name == "inv": return ("pow", args[0], _number(-1))
    if name in {"n2", "n3", "n4"}: return ("pow", args[0], _number(int(name[1])))
    if name == "expneg": return ("exp", ("mul", _number(-1), args[0]))
    return (name, *args)


def _parse(text, names, *, extended=False):
    """Keep the original grammar for callers validating training-time priors."""
    if text is None or not str(text).strip():
        raise BoundedExpressionError("empty_expression")
    text = str(text).strip()
    if len(text) > LIMITS["characters"]:
        raise BoundedExpressionError("text_limit")
    if "=" in text: text = text.split("=", 1)[1].strip()
    if ";" in text or "\n" in text or "\r" in text:
        raise BoundedExpressionError("multiline_or_statement")
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    text = text.replace("⋅", "*").replace("×", "*").replace("−", "-").replace("π", "pi")
    superscripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
    text = re.sub(r"(?<=[\w)])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)", lambda m: "**(" + m[1].translate(superscripts) + ")", text)
    text = re.sub(r"\b(?:numpy|np|math)\.", "", text).replace("^", "**")
    if extended:
        aliases = variable_aliases(names)
    else:
        aliases = {n: n for n in names}
        aliases.update({f"X{i}": n for i, n in enumerate(names)})
        aliases.update({f"x_{i}": n for i, n in enumerate(names)})
        if len(names) == 1: aliases["x"] = names[0]
    arity = EXTENDED_ARITY if extended else ARITY
    functions = FUNCTION_ALIASES if extended else {}
    tokens = [t.strip() for t in text.split(",")]
    first = functions.get(tokens[0], tokens[0])
    if first in arity and "(" not in text and (not extended or len(tokens) > 1):
        position = 0

        def prefix(depth=0):
            nonlocal position
            if depth > LIMITS["depth"] or position >= len(tokens):
                raise BoundedExpressionError("prefix_limit_or_incomplete")
            token = tokens[position]; position += 1
            if position > LIMITS["nodes"]: raise BoundedExpressionError("node_limit")
            op = functions.get(token, token)
            if op in arity:
                return _operation(op, tuple(prefix(depth + 1) for _ in range(arity[op])))
            if token in aliases: return ("variable", aliases[token])
            if token == "pi": return _number(math.pi)
            try: return _number(token)
            except (ValueError, OverflowError): raise BoundedExpressionError("unknown_prefix_atom")

        result = prefix()
        if position != len(tokens): raise BoundedExpressionError("extra_prefix_tokens")
        return result
    try: tree = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError): raise BoundedExpressionError("invalid_syntax")
    if sum(1 for _ in ast.walk(tree)) > LIMITS["nodes"]:
        raise BoundedExpressionError("node_limit")

    def visit(node, depth=0):
        if depth > LIMITS["depth"]: raise BoundedExpressionError("depth_limit")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return _number(node.value)
        if isinstance(node, ast.Name):
            if node.id in aliases: return ("variable", aliases[node.id])
            if node.id in {"pi", "E"}: return _number(math.pi if node.id == "pi" else math.e)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else _operation("neg", (value,))
        if isinstance(node, ast.BinOp):
            operators = {ast.Add:"add", ast.Sub:"sub", ast.Mult:"mul", ast.Div:"div", ast.Pow:"pow"}
            if type(node.op) in operators:
                return _operation(operators[type(node.op)], (visit(node.left, depth+1), visit(node.right, depth+1)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = "abs" if node.func.id == "Abs" else node.func.id
            name = functions.get(name, name)
            if name in arity and len(node.args) == arity[name]:
                return _operation(name, tuple(visit(arg, depth+1) for arg in node.args))
        raise BoundedExpressionError("unsupported_syntax_or_symbol")

    return visit(tree.body)


def _multiply(a, b, budget):
    result = {}
    for left, lc in a.items():
        for right, rc in b.items():
            budget.tick()
            factors = Counter(dict(left)); factors.update(dict(right))
            key = tuple(sorted(((atom, power) for atom, power in factors.items() if power), key=repr))
            result[key] = result.get(key, 0.) + lc * rc
            if len(result) > LIMITS["terms"]: raise BoundedExpressionError("term_limit")
    if not all(math.isfinite(v) for v in result.values()): raise BoundedExpressionError("coefficient_overflow")
    return {k:v for k,v in result.items() if v != 0}


def _poly(node, budget):
    budget.tick()
    name, *args = node
    if name == "number": return {} if args[0] == 0 else {():args[0]}
    if name == "add":
        result = {}
        for arg in args:
            for k,v in _poly(arg,budget).items():
                budget.tick(); result[k] = result.get(k,0.) + v
                if len(result)>LIMITS["terms"]: raise BoundedExpressionError("term_limit")
        return {k:v for k,v in result.items() if v != 0}
    if name == "mul":
        result = {():1.}
        for arg in args: result = _multiply(result, _poly(arg,budget), budget)
        return result
    if name == "pow" and args[1][0] == "number":
        power = args[1][1]
        if power.is_integer() and 0 <= power <= LIMITS["expanded_power"]:
            result, base = {():1.}, _poly(args[0],budget)
            for _ in range(int(power)): result = _multiply(result,base,budget)
            return result
    return {((node, 1),):1.}


def _records(node, budget):
    def atom_record(atom):
        name, *args = atom
        if name == "variable": return ("variable", args[0]), []
        signatures, coefficients = [], []
        for i, arg in enumerate(args):
            if name == "pow" and i == 1 and arg[0] == "number":
                signatures.append(("exponent", arg[1])); continue
            records = _records(arg,budget)
            signatures.append(tuple(r[0] for r in records))
            coefficients.extend(c for _,cs in records for c in cs)
        return (name,tuple(signatures)), coefficients

    records = []
    for monomial, scale in _poly(node,budget).items():
        coefficients, factors = [scale], []
        for atom, power in monomial:
            signature, values = atom_record(atom)
            factors.append((signature,power)); coefficients.extend(values)
        records.append((tuple(sorted(factors,key=repr)),coefficients))
    return sorted(records,key=repr)


def _evaluate(node, values):
    name, *args = node
    if name == "number": return args[0]
    if name == "variable": return values[args[0]]
    evaluated = [_evaluate(arg, values) for arg in args]
    if name == "add": return np.add(*evaluated)
    if name == "mul": return np.multiply(*evaluated)
    if name == "pow": return np.power(*evaluated)
    return FUNCTIONS[name](*evaluated)


def _numerical(found, truth, names):
    rng = np.random.Generator(np.random.PCG64(20261110))
    n = LIMITS["probes"]
    scales = np.resize(np.array([.25,1.,4.]),n)
    values = {}
    for name in names:
        signs = rng.choice(np.array([-1.,1.]),n)
        signs[:n//3] = 1.  # Shared positive pool for log/root domains.
        values[name] = rng.uniform(.05,2.,n)*scales*signs
    with np.errstate(all="ignore"):
        a = np.broadcast_to(np.asarray(_evaluate(found,values),dtype=float),(n,))
        b = np.broadcast_to(np.asarray(_evaluate(truth,values),dtype=float),(n,))
        fa,fb = np.isfinite(a),np.isfinite(b)
        mask = fa & fb
        common = int(mask.sum())
        fields = dict(approximate_equivalence_common_probes=common,
                      approximate_equivalence_probe_coverage=common/n,
                      approximate_equivalence_total_probes=n)
        if common < LIMITS["minimum_common"]:
            return dict(**fields,approximate_equivalence=None,approximate_equivalence_status="insufficient_common_domain")
        if not np.array_equal(fa,fb):
            return dict(**fields,approximate_equivalence=0,approximate_equivalence_status="sampled_domain_mismatch")
        match = np.all(np.abs(a[mask]-b[mask]) <= 1e-8+1e-6*np.maximum(np.abs(a[mask]),np.abs(b[mask])))
        return dict(**fields,approximate_equivalence=int(match),approximate_equivalence_status="evaluated_approximate")


def expression_metrics_fast(expression, ground_truth=None, variable_names=(), evaluate_algebraic=False,
                            *, metric_version=None):
    """Finite-work support/coefficients and sampled agreement; never prove equality."""
    if evaluate_algebraic:
        raise ValueError("Strict algebraic proving is unavailable in the bounded evaluator")
    extended = metric_version in (None, "4.1")
    started = time.perf_counter()
    result = dict(ground_truth_expression=ground_truth,
                  expression_complexity=None, exact_recovery=None, structural_recovery=None,
                  exact_recovery_semantics="bounded_syntactic_additive_support_ignoring_coefficients",
                  structural_recovery_metric_version=STRUCTURE_VERSION,
                  coefficient_error=None, coefficient_error_metric_version=COEFFICIENT_VERSION,
                  algebraic_exact_recovery=None, algebraic_evaluator_status="disabled_fast_protocol",
                  approximate_equivalence=None, approximate_equivalence_status="not_applicable",
                  expression_evaluation_protocol=PROTOCOL if extended else LEGACY_PROTOCOL,
                  recovery_evaluator_status="not_applicable",
                  expression_evaluator_limits=dict(LIMITS))
    try:
        if expression is not None and len(str(expression)) <= LIMITS["characters"]:
            result["expression_complexity"] = len(re.findall(r"[A-Za-z_]\w*|\d+(?:\.\d*)?|\*\*|[-+*/^]",str(expression))) or None
        names = tuple(variable_names)
        if len(names)>LIMITS["variables"] or len(set(names))!=len(names): raise BoundedExpressionError("variable_limit_or_duplicates")
        found = _parse(expression, names, extended=extended)
        if ground_truth in (None,""): return result
        truth = _parse(ground_truth, names, extended=extended)
        result["recovery_evaluator_status"] = "evaluated"
        try:
            budget = Budget()
            a,b = _records(found,budget),_records(truth,budget)
            result["structural_work_units"] = budget.used
            support = int([r[0] for r in a] == [r[0] for r in b])
            result.update(exact_recovery=support,structural_recovery=support,structural_evaluator_status="evaluated_bounded")
            if support:
                av=np.asarray([v for _,cs in a for v in cs]);bv=np.asarray([v for _,cs in b for v in cs])
                if av.shape == bv.shape and np.isfinite(av).all() and np.isfinite(bv).all():
                    denominator=float(np.linalg.norm(bv)); error=float(np.linalg.norm(av-bv))
                    if math.isfinite(error) and math.isfinite(denominator): result["coefficient_error"]=error/denominator if denominator else error
        except (BoundedExpressionError, OverflowError, RecursionError) as exc:
            result.update(structural_evaluator_status="abstained_limit",structural_evaluator_error=str(exc),recovery_evaluator_status="partial")
        try: result.update(_numerical(found,truth,names))
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            result.update(approximate_equivalence_status="abstained_evaluation",approximate_equivalence_error=str(exc))
    except (BoundedExpressionError, ValueError, OverflowError, RecursionError) as exc:
        result.update(recovery_evaluator_status="unparsed" if ground_truth not in (None,"") else "not_applicable",expression_evaluator_error=str(exc),approximate_equivalence_status="unparsed")
    finally:
        result["expression_evaluator_seconds"] = time.perf_counter()-started
    return result
