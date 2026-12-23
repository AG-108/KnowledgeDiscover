"""Private score-only child, anchored to its own frozen expression module."""
import importlib.util
import json
from pathlib import Path
import sys


def main():
    # Avoid importing another installed kd package when the caller's cwd differs.
    path = Path(__file__).with_name("expression.py")
    spec = importlib.util.spec_from_file_location("_frozen_expression_for_algebraic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    job = json.load(sys.stdin)
    found = module.expression_sympy(job["expression"], job["variable_names"])
    truth = module.expression_sympy(job["ground_truth"], job["variable_names"])
    result = dict(algebraic_exact_recovery=None, status="unparsed")
    if found is not None and truth is not None:
        import sympy as sp
        try:
            result.update(algebraic_exact_recovery=int(sp.simplify(found-truth)==0), status="evaluated")
        except (TypeError, ValueError, NotImplementedError) as exc:
            result.update(status="evaluator_error", error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
