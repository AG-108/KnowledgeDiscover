"""Shared expression parsing and structural recovery metrics."""

import re

SR_STRUCTURE_METRIC_VERSION = "1.0"
SR_COEFFICIENT_METRIC_VERSION = "2.0"


_PREFIX_ARITY = {
    "add": 2,
    "sub": 2,
    "mul": 2,
    "div": 2,
    "pow": 2,
    "n2": 1,
    "n3": 1,
    "n4": 1,
    "neg": 1,
    "sin": 1,
    "cos": 1,
    "tan": 1,
    "exp": 1,
    "expneg": 1,
    "log": 1,
    "sqrt": 1,
    "abs": 1,
    "tanh": 1,
}


def _prefix_sympy(text):
    """Parse the comma-separated prefix notation used by PDE discovery models."""
    import sympy as sp

    tokens = [token.strip() for token in text.split(",") if token.strip()]
    if not tokens or tokens[0].lower() not in {*_PREFIX_ARITY, "diff", "diff2", "diff3"}:
        return None
    position = 0

    def parse():
        nonlocal position
        if position >= len(tokens):
            raise ValueError("Incomplete prefix expression")
        token = tokens[position]
        position += 1
        lower = token.lower()
        if lower in {"diff", "diff2", "diff3"}:
            field, coordinate = parse(), parse()
            order = {"diff": 1, "diff2": 2, "diff3": 3}[lower]
            field_name = str(field).replace("1", "")
            axis = {"x1": "x", "x2": "y", "x3": "z"}.get(str(coordinate), str(coordinate))
            return sp.Symbol(f"{field_name}_{axis * order}")
        if lower in _PREFIX_ARITY:
            args = [parse() for _ in range(_PREFIX_ARITY[lower])]
            operations = {
                "add": lambda a, b: a + b,
                "sub": lambda a, b: a - b,
                "mul": lambda a, b: a * b,
                "div": lambda a, b: a / b,
                "pow": lambda a, b: a**b,
                "n2": lambda a: a**2,
                "n3": lambda a: a**3,
                "n4": lambda a: a**4,
                "neg": lambda a: -a,
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "exp": sp.exp,
                "expneg": lambda a: sp.exp(-a),
                "log": sp.log,
                "sqrt": sp.sqrt,
                "abs": sp.Abs,
                "tanh": sp.tanh,
            }
            return operations[lower](*args)
        if lower == "const":
            return sp.Symbol("const")
        try:
            return sp.Float(token)
        except ValueError:
            aliases = {"u1": "u", "u2": "v", "u3": "w"}
            return sp.Symbol(aliases.get(lower, token))

    result = parse()
    if position != len(tokens):
        raise ValueError("Extra tokens in prefix expression")
    return result


_PRETTY_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_PRETTY_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


def _normalize_pretty_expression(text):
    """Translate unambiguous single-line PhySO display glyphs to infix text.

    Multi-line SymPy pretty output encodes fractions and powers by position;
    flattening it would change the expression, so leave it unparsed.
    """
    if text.isascii():
        return text
    if "\n" in text or "\r" in text:
        return None
    text = text.translate(_PRETTY_SUBSCRIPT_DIGITS)
    text = (
        text.replace("⋅", "*")
        .replace("×", "*")
        .replace("−", "-")
        .replace("π", "pi")
    )
    text = re.sub(
        r"(?<=[\w)])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
        lambda match: f"**({match.group(1).translate(_PRETTY_SUPERSCRIPT_DIGITS)})",
        text,
    )
    return text if text.isascii() else None


def expression_sympy(text, variable_names=(), *, aliases=None, elementwise_extrema=False):
    """Convert common baseline expression formats to one SymPy expression."""
    import sympy as sp

    if text is None or not str(text).strip():
        return None
    text = str(text).strip()
    if ";" in text:
        return None
    if "=" in text:
        text = text.split("=", 1)[1].strip()
    text = _normalize_pretty_expression(text)
    if text is None:
        return None
    try:
        prefix = _prefix_sympy(text)
        if prefix is not None:
            return prefix
    except (TypeError, ValueError, IndexError):
        return None
    if aliases is None:
        symbols = {name: sp.Symbol(name) for name in variable_names}
        for index, name in enumerate(variable_names):
            symbols[f"X{index}"] = symbols[name]
            symbols[f"x_{index}"] = symbols[name]
        if len(variable_names) == 1:
            symbols["x"] = symbols[variable_names[0]]
    else:
        symbols = {token: sp.Symbol(name) for token, name in aliases.items()}
    for compact, expanded in {
        "ut": "u_t",
        "ux": "u_x",
        "uxx": "u_xx",
        "uxxx": "u_xxx",
        "uy": "u_y",
        "uyy": "u_yy",
        "uyyy": "u_yyy",
        "uxy": "u_xy",
    }.items():
        if aliases is None or compact not in symbols:
            symbols[compact] = symbols.get(expanded, sp.Symbol(expanded))
    functions = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "pow": lambda a, b: a**b,
        "n2": lambda a: a**2,
        "n3": lambda a: a**3,
        "n4": lambda a: a**4,
        "neg": lambda a: -a,
        "inv": lambda a: 1 / a,
        "max": sp.Max,
        "min": sp.Min,
        "abs": sp.Abs,
        "Abs": sp.Abs,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "expneg": lambda a: sp.exp(-a),
        "log": sp.log,
        "sqrt": sp.sqrt,
        "tanh": sp.tanh,
        "pi": sp.pi,
    }
    if elementwise_extrema:
        # NumPy's binary operators broadcast scalars. SymPy Max/Min instead
        # compile to a reduction over a potentially ragged array.
        for name in ("maximum", "minimum"):
            functions[name] = sp.Function(name, nargs=2)
    text = re.sub(r"\b(?:numpy|np|math)\.", "", text).replace("^", "**")
    try:
        return sp.sympify(text, locals={**functions, **symbols})
    except (TypeError, ValueError, SyntaxError, sp.SympifyError):
        return None


def _structural_node(node, variable_symbols):
    """Return a coefficient-free expression signature and aligned coefficients.

    Numeric exponents are retained because they define term form (``x**2`` is
    structurally different from ``x**3``).  Other numeric constants are treated
    as coefficients, including scales and offsets inside function arguments.
    """
    import sympy as sp

    variables = set(variable_symbols)
    if not (node.free_symbols & variables) and node.is_number:
        try:
            value = float(node.evalf())
        except (TypeError, ValueError, OverflowError):
            value = None
        return ("constant",), ([] if value is None else [value])
    if isinstance(node, sp.Symbol):
        return ("symbol", str(node)), []
    if isinstance(node, sp.Add):
        records = [_structural_term_record(arg, variables) for arg in node.args]
        records.sort(key=lambda item: repr(item[0]))
        return (
            ("add", tuple(item[0] for item in records)),
            [value for _, values in records for value in values],
        )
    if isinstance(node, sp.Mul):
        scale = sp.S.One
        children = []
        for arg in node.args:
            if not (arg.free_symbols & variables) and arg.is_number:
                scale *= arg
            else:
                children.append(_structural_node(arg, variables))
        try:
            coefficients = [float(scale.evalf())]
        except (TypeError, ValueError, OverflowError):
            coefficients = []
        children.sort(key=lambda item: repr(item[0]))
        signatures = tuple(item[0] for item in children)
        coefficients.extend(value for _, values in children for value in values)
        if not signatures:
            return ("constant",), coefficients
        if len(signatures) == 1:
            return signatures[0], coefficients
        return ("mul", signatures), coefficients
    if isinstance(node, sp.Pow):
        base_signature, coefficients = _structural_node(node.base, variables)
        # The exponent is part of the term definition, not a fitted coefficient.
        exponent_signature = sp.srepr(sp.simplify(node.exp))
        return ("pow", base_signature, exponent_signature), coefficients
    if isinstance(node, sp.Function):
        arguments = [_structural_term_record(arg, variables) for arg in node.args]
        return (
            (node.func.__name__, tuple(item[0] for item in arguments)),
            [value for _, values in arguments for value in values],
        )
    children = [_structural_node(arg, variables) for arg in node.args]
    return (
        (node.func.__name__, tuple(item[0] for item in children)),
        [value for _, values in children for value in values],
    )


def _structural_term_record(term, variable_symbols):
    """Return one additive term's signature and coefficient vector."""
    import sympy as sp

    signature, coefficients = _structural_node(term, variable_symbols)
    if not isinstance(term, sp.Mul) and not (
        not (term.free_symbols & set(variable_symbols)) and term.is_number
    ):
        # Every nonconstant additive term has an amplitude, even when it is 1.
        coefficients = [1.0, *coefficients]
    return signature, coefficients


def _structural_terms(expression, variable_symbols):
    """Expand algebraic sums and return sorted term records."""
    import sympy as sp

    # Full simplify can be extremely expensive for large GP expressions and is
    # unnecessary for term-support extraction. SymPy parsing has already
    # canonicalized elementary arithmetic; expansion exposes additive support.
    expanded = sp.expand(expression)
    terms = sp.Add.make_args(expanded)
    records = [_structural_term_record(term, set(variable_symbols)) for term in terms]
    return sorted(records, key=lambda item: (repr(item[0]), tuple(item[1])))


def _relative_coefficient_error(discovered_records, truth_records):
    """Return aligned relative L2 error after structural equivalence is known."""
    import numpy as np

    discovered = np.asarray(
        [value for _, values in discovered_records for value in values], dtype=float
    )
    truth = np.asarray([value for _, values in truth_records for value in values], dtype=float)
    if discovered.shape != truth.shape or not np.isfinite(discovered).all() or not np.isfinite(truth).all():
        return None
    denominator = float(np.linalg.norm(truth))
    numerator = float(np.linalg.norm(discovered - truth))
    return numerator / denominator if denominator else numerator


def _normalize_polynomial_denominators(expression):
    """Make polynomial bases of negative integer powers monic.

    Fix only the arbitrary nonzero numeric denominator scale, using lexical
    symbol order for multivariate leading terms. Do not cancel factors, combine
    fractions, drop small terms, or apply identities to nonpolynomial bases.
    The outer factor compensates for the scale, including its sign and power.
    This is a coefficient-comparison convention, not a domain/pole certificate.
    """
    import sympy as sp

    if not expression.args:
        return expression
    arguments = tuple(_normalize_polynomial_denominators(arg) for arg in expression.args)
    node = expression if arguments == expression.args else expression.func(*arguments)
    if not isinstance(node, sp.Pow) or node.exp.is_Integer is not True or node.exp >= 0:
        return node
    generators = sorted(node.base.free_symbols, key=str)
    if not generators:
        return node
    try:
        polynomial = sp.Poly(node.base, *generators)
    except sp.PolynomialError:
        return node
    scale = polynomial.LC()
    if scale.is_number is not True or scale.is_real is not True or scale.is_finite is not True or scale == 0:
        return node
    # Reconstruct with an exact unit leading coefficient. A Float(1) factor
    # would otherwise add a spurious nested amplitude for e.g. (x*y + 1)**-1.
    terms = []
    for powers, coefficient in polynomial.terms():
        normalized = coefficient / scale
        if normalized == 1 or normalized == sp.Float(1):
            normalized = sp.S.One
        terms.append(normalized * sp.Mul(*(symbol**power for symbol, power in zip(generators, powers))))
    return scale**node.exp * sp.Add(*terms)**node.exp


def expression_metrics(expression, ground_truth=None, variable_names=(), evaluate_algebraic=True,
                       *, coefficient_metric_version=SR_COEFFICIENT_METRIC_VERSION):
    """Return complexity, structural recovery, and separate coefficient error.

    ``exact_recovery`` is retained as the public compatibility field, but from
    protocol 2.1 it means exact additive-term structural recovery while ignoring
    numeric coefficients.  Strict algebraic equality remains available as
    ``algebraic_exact_recovery``.

    Coefficient v2 fixes polynomial-denominator scale/sign before comparing
    aligned coefficients. Structural support stays at v1 on the original
    expression; v2 is not general algebraic-equivalence recovery. Pass "1.0"
    explicitly to reproduce legacy coefficient diagnostics on retained text.
    """
    import sympy as sp

    if coefficient_metric_version not in {"1.0", SR_COEFFICIENT_METRIC_VERSION}:
        raise ValueError(f"Unsupported coefficient metric version: {coefficient_metric_version}")
    discovered = expression_sympy(expression, variable_names)
    complexity_text = str(expression).split("=", 1)[-1]
    tokens = re.findall(
        r"[A-Za-z_]\w*|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\*\*|[-+*/^]",
        complexity_text,
    )
    complexity = len(tokens) if tokens else None
    structural = None
    algebraic = None
    coefficient_error = None
    truth = expression_sympy(ground_truth, variable_names)
    if discovered is not None and truth is not None:
        try:
            algebraic = (
                int(sp.simplify(discovered - truth) == 0)
                if evaluate_algebraic else None
            )
        except (TypeError, ValueError, NotImplementedError):
            algebraic = None
        try:
            symbols = [sp.Symbol(name) for name in variable_names]
            if not symbols:
                symbols = sorted(discovered.free_symbols | truth.free_symbols, key=str)
            discovered_records = _structural_terms(discovered, symbols)
            truth_records = _structural_terms(truth, symbols)
            structural = int(
                [record[0] for record in discovered_records]
                == [record[0] for record in truth_records]
            )
        except (TypeError, ValueError, NotImplementedError, OverflowError):
            structural = None
        if structural:
            try:
                if coefficient_metric_version == "2.0":
                    discovered_records = _structural_terms(
                        _normalize_polynomial_denominators(discovered), symbols
                    )
                    truth_records = _structural_terms(
                        _normalize_polynomial_denominators(truth), symbols
                    )
                # Normalization must not misalign two different term forms.
                if [r[0] for r in discovered_records] == [r[0] for r in truth_records]:
                    coefficient_error = _relative_coefficient_error(
                        discovered_records, truth_records
                    )
            except (TypeError, ValueError, NotImplementedError, OverflowError):
                coefficient_error = None
    return {
        "ground_truth_expression": ground_truth,
        "expression_complexity": complexity,
        "exact_recovery": structural,
        "structural_recovery": structural,
        "exact_recovery_semantics": "additive_term_structure_ignoring_numeric_coefficients",
        "structural_recovery_metric_version": SR_STRUCTURE_METRIC_VERSION,
        "algebraic_exact_recovery": algebraic,
        "coefficient_error": coefficient_error,
        "coefficient_error_metric_version": coefficient_metric_version,
        "recovery_evaluator_status": (
            "not_applicable"
            if ground_truth in (None, "")
            else ("evaluated" if structural is not None else "unparsed")
        ),
    }
