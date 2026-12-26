"""Independent rewrite check. No baseline imports or fitted models."""
import pytest

from kd.evaluation.rewrite_recovery import (
    RESCORE_VERSION, VERSION, rewrite_tolerant_recovery,
)


def score(found, truth, **opts):
    return rewrite_tolerant_recovery(found, truth, ["x1"], version=RESCORE_VERSION, **opts)


@pytest.mark.parametrize("op", ["maximum", "minimum"])
def test_numpy_binary_extrema_broadcast_and_retain_constant(op):
    found = f"1/np.{op}(x1, 1e-6)"
    result = score(found, f"1/{op}(x1, 1e-6)")
    assert result["rewrite_recovery"] == 1
    assert result["rewrite_recovery_common_probes"] == 384
    assert result["rewrite_recovery_free_constants"] == 1
    assert score(found, "1/x1")["rewrite_recovery"] == 0
    old = rewrite_tolerant_recovery(found, "1/x1", ["x1"])
    assert old["rewrite_recovery_version"] == VERSION
    assert old["rewrite_recovery"] is None


def test_only_overflow_with_witness_is_a_negative():
    # Coefficients within 5% cannot eliminate the exponential.
    result = score("0.04*exp(150.0*x1)", "x1")
    assert 64 <= result["rewrite_recovery_common_probes"] < 384
    assert result["rewrite_recovery_status"] == "excluded_by_interval"
    assert result["rewrite_recovery"] == 0
    assert result["rewrite_recovery_relative_residual_lower_bound"] > 1e-6
    # An admissible zero coefficient could remove the whole term.
    uncertain = score("1e-10*exp(150.0*x1)", "0")
    assert uncertain["rewrite_recovery"] is None
    assert uncertain["rewrite_recovery_status"] == "residual_overflow"


def test_probe_intersection_and_unknown_symbols_still_abstain():
    result = score("maximum(x1,1e-6)", "log(x1+1.4)", minimum_common=348)
    assert result["rewrite_recovery_common_probes"] == 347
    assert result["rewrite_recovery_status"] == "insufficient_common_domain"
    assert result["rewrite_recovery"] is None
    assert score("maximum(x1,q)", "x1")["rewrite_recovery_status"] == "unknown_symbols"


def test_nested_exponential_and_parameter_tolerance():
    result = rewrite_tolerant_recovery(
        "(0.00030599732-y)*131.04088*exp(exp(cos(y*44313.445))*z*(-64493.35))",
        "dy/dt = 0.04*x - 30000000.0*y**2 - 10000.0*y*z",
        ["x", "y", "z"], version=RESCORE_VERSION)
    assert result["rewrite_recovery_common_probes"] == 261
    assert result["rewrite_recovery"] == 0
    for value, expected in [(1.04, 1), (1.06, 0)]:
        assert score(f"{value}*x1", "x1")["rewrite_recovery"] == expected
