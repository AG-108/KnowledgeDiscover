"""Analytic contracts for the new approximate, finite-work evaluator."""
import importlib.util
from pathlib import Path
import time

import pytest

_PATH = Path(__file__).resolve().parents[1]/"kd/evaluation/expression_fast.py"
_SPEC = importlib.util.spec_from_file_location("fast_metric_test",_PATH)
fast = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fast)


@pytest.mark.parametrize("found,truth", [
    ("x+x", "2*x"), ("x*(x+1)", "x**2+x"),
    ("sin(x)**2+cos(x)**2", "1"), ("2*x/(2*x+2)","x/(x+1)"),
    ("add,mul,2,x,1", "2*x+1"), ("np.sin(X0)", "sin(x)"),
])
def test_numerical_agreement_is_explicitly_approximate(found,truth):
    r=fast.expression_metrics_fast(found,truth,("x",))
    assert r["approximate_equivalence"] == 1
    assert r["algebraic_exact_recovery"] is None
    assert r["expression_evaluation_protocol"] == fast.PROTOCOL


def test_structure_and_coefficients_remain_different_questions():
    r=fast.expression_metrics_fast("2*x+3","x+1",("x",))
    assert r["structural_recovery"] == 1
    assert r["coefficient_error"] > .1
    assert r["approximate_equivalence"] == 0
    assert fast.expression_metrics_fast("x**3","x**2",("x",))["structural_recovery"] == 0


def test_nested_function_coefficients_are_measured():
    r=fast.expression_metrics_fast("sin(2*x)","sin(3*x)",("x",))
    assert r["structural_recovery"] == 1
    assert r["coefficient_error"] > 0
    assert r["approximate_equivalence"] == 0


def test_domains_and_insufficient_coverage_are_not_silently_discarded():
    r=fast.expression_metrics_fast("log(abs(x))","log(x)",("x",))
    assert r["approximate_equivalence"] == 0
    assert r["approximate_equivalence_status"] == "sampled_domain_mismatch"
    r=fast.expression_metrics_fast("sqrt(-abs(x)-1)","sqrt(-abs(x)-2)",("x",))
    assert r["approximate_equivalence"] is None
    assert r["approximate_equivalence_status"] == "insufficient_common_domain"


def test_multivariate_probe_signs_cover_mixed_orthants():
    r=fast.expression_metrics_fast("abs(x*y)","x*y",("x","y"))
    assert r["approximate_equivalence"] == 0
    assert r["approximate_equivalence_common_probes"] == fast.LIMITS["probes"]


def test_trig_identity_does_not_masquerade_as_structural_identity():
    r=fast.expression_metrics_fast("sin(x)**2+cos(x)**2","1",("x",))
    assert r["structural_recovery"] == 0
    assert r["approximate_equivalence"] == 1


def test_limits_abstain_but_still_allow_numeric_diagnostic():
    r=fast.expression_metrics_fast("(x+1)**10000","x",("x",))
    assert r["expression_evaluator_seconds"] < 2
    r=fast.expression_metrics_fast("(x+1)*(x+2)*(x+3)*(x+4)*(x+5)*(x+6)*(x+7)*(x+8)","x",("x",))
    assert r["expression_evaluator_seconds"] < 2


@pytest.mark.parametrize("text", ["__import__('os').system('false')","x[0]","x; y","lambda x:x","unknown(x)",
                                  "ln(x,2)", "power(x)", "maximum(x)", "x2", "x0", "x\ny"])
def test_rejected_syntax_is_unknown_not_zero(text):
    r=fast.expression_metrics_fast(text,"x",("x",))
    assert r["structural_recovery"] is None
    assert r["approximate_equivalence"] is None


@pytest.mark.parametrize("candidate,truth", [
    ("x1 + 2*x2", "x + 2*v"),
    ("add,mul,X0,x2,x_1", "x*v+v"),
    ("ln(x1)", "log(x)"),
    ("ln,x1", "log(x)"),
    ("square(x) + np.power(v, 3)", "x**2 + v**3"),
    ("maximum(x1,x2)", "max(x,v)"),
    ("arctan(x2)", "atan(v)"),
])
def test_exporter_aliases_are_scoring_only_and_versioned(candidate, truth):
    names = ("x", "v")
    new = fast.expression_metrics_fast(candidate, truth, names, metric_version="4.1")
    assert new["expression_evaluation_protocol"] == "expression-fast-v4.1"
    assert new["structural_recovery"] == new["approximate_equivalence"] == 1
    old = fast.expression_metrics_fast(candidate, truth, names, metric_version="4.0")
    assert old["expression_evaluation_protocol"] == "expression-fast-v4"
    assert old["structural_recovery"] is None
    with pytest.raises(fast.BoundedExpressionError):
        fast._parse(candidate, names)  # Prior validation must keep its original grammar.


@pytest.mark.parametrize("name", ["x1", "X0", "x_0"])
def test_declared_column_names_take_precedence_over_position(name):
    result = fast.expression_metrics_fast(name, "first", ("first", name))
    assert result["structural_recovery"] == result["approximate_equivalence"] == 0


def test_parser_work_and_text_limits():
    for text in ["x+"*4000+"x","sin("*100+"x"+")"*100,"x"*70000]:
        started=time.monotonic()
        r=fast.expression_metrics_fast(text,"x",("x",))
        assert time.monotonic()-started < 2
        assert r["approximate_equivalence"] is None


def test_unknown_truth_and_determinism():
    assert fast.expression_metrics_fast("x","x",("x",),evaluate_algebraic=False)["approximate_equivalence"] == 1
    with pytest.raises(ValueError,match="Strict algebraic"):
        fast.expression_metrics_fast("x","x",("x",),evaluate_algebraic=True)
    assert fast.expression_metrics_fast("x",None,("x",))["recovery_evaluator_status"] == "not_applicable"
    a=fast.expression_metrics_fast("sin(x)","x",("x",))
    b=fast.expression_metrics_fast("sin(x)","x",("x",))
    a.pop("expression_evaluator_seconds");b.pop("expression_evaluator_seconds")
    assert a == b


def test_evaluator_never_uses_general_symbolic_simplification(monkeypatch):
    import sympy
    monkeypatch.setattr(sympy,"simplify",lambda *a,**k:pytest.fail("unbounded simplify"))
    assert fast.expression_metrics_fast("2*x", "x+x", ("x",))["approximate_equivalence"] == 1
