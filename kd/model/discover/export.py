"""Export scalar one-dimensional DISCOVER/SPR expressions for PDE evaluation."""

import ast


def scalar_pde_rhs(text):
    """Convert native calls and expand spatial derivatives of composite fields.

    Torch's _t suffix identifies the backend, not time differentiation.
    Fitted coefficients and strict arithmetic semantics are retained.
    """
    import sympy as sp

    x = sp.Symbol("x")
    field = sp.Function("u")(x)
    names = {"u": field, "u1": field, "x": x, "x1": x}
    for order in range(1, 5):
        names["u_" + "x" * order] = sp.diff(field, x, order)
    binary = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
              ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
              ast.Pow: lambda a, b: a ** b}
    calls = {"add": binary[ast.Add], "sub": binary[ast.Sub],
             "mul": binary[ast.Mult], "div": binary[ast.Div], "pow": binary[ast.Pow],
             "n2": lambda a: a**2, "n3": lambda a: a**3, "n4": lambda a: a**4,
             "neg": lambda a: -a, "sin": sp.sin, "cos": sp.cos,
             "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
             "abs": sp.Abs, "tanh": sp.tanh}

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](convert(node.left), convert(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id.removesuffix("_t")
            args = [convert(arg) for arg in node.args]
            if name in {"diff", "diff2", "diff3", "diff4"}:
                if len(args) != 2 or args[1] != x:
                    raise ValueError("Scalar PDE export requires differentiation with respect to x")
                return sp.diff(args[0], x, 1 if name == "diff" else int(name[-1]))
            if name in calls:
                return calls[name](*args)
        raise ValueError(f"Unsupported DISCOVER/SPR expression node: {ast.dump(node)}")

    text = str(text).strip()
    if "=" in text:
        lhs, text = text.split("=", 1)
        if lhs.strip() not in {"u_t", "ut", "d(u1)/dt"}:
            raise ValueError("Expected an explicit scalar PDE RHS")
    expression = convert(ast.parse(text.strip(), mode="eval").body)
    if expression.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValueError("Nonfinite native PDE expression")
    substitutions = {
        derivative: sp.Symbol("u_" + "x" * sum(order for _, order in derivative.variable_count))
        for derivative in expression.atoms(sp.Derivative)
        if derivative.expr == field and all(axis == x for axis, _ in derivative.variable_count)
    }
    expression = expression.xreplace(substitutions).subs(field, sp.Symbol("u"))
    if expression.has(sp.Derivative):
        raise ValueError("Unresolved derivative in native PDE expression")
    return "u_t = " + str(sp.expand(expression))
