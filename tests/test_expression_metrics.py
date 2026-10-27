"""Analytic metric contracts; no fitting, datasets, or optional model imports."""
import importlib.util
from pathlib import Path
import unittest

import sympy as sp


_SOURCE = Path(__file__).resolve().parents[1] / "kd/evaluation/expression.py"
_SPEC = importlib.util.spec_from_file_location("expression_metrics_under_test", _SOURCE)
expression = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(expression)


class CoefficientMetricsTests(unittest.TestCase):
    def metrics(self, found, truth, names=("s",), version="2.0"):
        return expression.expression_metrics(
            found, truth, names, evaluate_algebraic=False, coefficient_metric_version=version,
        )

    def test_reported_sign_and_scaling_counterexamples(self):
        truth = "-1.3*s/(s+0.45)"
        for found, old_error in [("1.3*s/(-s-0.45)", 2), ("-2.6*s/(2*s+0.9)", 1)]:
            with self.subTest(found=found):
                old = self.metrics(found, truth, version="1.0")
                new = self.metrics(found, truth)
                self.assertAlmostEqual(old["coefficient_error"], old_error)
                self.assertLess(new["coefficient_error"], 1e-14)
                self.assertEqual(new["structural_recovery"], 1)
                self.assertEqual(new["structural_recovery_metric_version"], "1.0")
                self.assertEqual(new["coefficient_error_metric_version"], "2.0")

    def test_arbitrary_common_scales_and_denominator_powers(self):
        # Exact rationals give an independent algebraic oracle. Include a
        # product monomial, multivariate ordering, and inverse squared bases.
        s, t = sp.symbols("s t")
        for base in [s + sp.Rational(9, 20), s*t + 2, s + 2*t + 3]:
            for power in [1, 2, 3]:
                truth = -sp.Rational(13, 10)*s/base**power
                for scale in [-7, sp.Rational(-1, 4), sp.Rational(1, 3), 5]:
                    found = -sp.Rational(13, 10)*s*scale**power/(scale*base)**power
                    with self.subTest(base=base, power=power, scale=scale):
                        self.assertEqual(sp.cancel(found-truth), 0)
                        scores = self.metrics(str(found), str(truth), ("s", "t"))
                        self.assertEqual(scores["structural_recovery"], 1)
                        self.assertLess(scores["coefficient_error"], 1e-14)

    def test_wrong_coefficients_remain_wrong_and_scale_invariant(self):
        truth = "-1.3*s/(s+0.45)"
        a = self.metrics("-1.4*s/(s+0.6)", truth)
        b = self.metrics("9.8*s/(-7*s-4.2)", truth)
        self.assertGreater(a["coefficient_error"], 0.01)
        self.assertAlmostEqual(a["coefficient_error"], b["coefficient_error"])

    def test_float_and_exact_coefficients_align(self):
        for found, truth in [("2.0*s/(2.0*s+2.0)", "s/(s+1)"),
                             ("2.0/(2.0*s*t+2.0)", "1/(s*t+1)")]:
            with self.subTest(found=found):
                scores = self.metrics(found, truth, ("s", "t"))
                self.assertLess(scores["coefficient_error"], 1e-14)

    def test_strict_structure_and_complexity_unchanged(self):
        for found, truth in [("s+4.2e-13", "s"), ("s/(s**3+1)", "s/(s**2+1)"),
                             ("s+1", "s"), ("s/(s+1)", "s/(s+1)+1e-14")]:
            with self.subTest(found=found):
                old = self.metrics(found, truth, version="1.0")
                new = self.metrics(found, truth)
                self.assertEqual(new["structural_recovery"], 0)
                self.assertIsNone(new["coefficient_error"])
                for key in ["structural_recovery", "expression_complexity", "recovery_evaluator_status"]:
                    self.assertEqual(old[key], new[key])

    def test_nonrational_metrics_unchanged(self):
        for found, truth in [("2*s+1", "3*s+1"), ("sin(1.4*s)", "sin(1.5*s)"),
                             ("s+0.33333334", "s+1/3"), ("s**2", "s**2"),
                             ("2/(sin(s)+0.5)", "3/(sin(s)+0.5)")]:
            with self.subTest(found=found):
                self.assertEqual(self.metrics(found, truth)["coefficient_error"],
                                 self.metrics(found, truth, version="1.0")["coefficient_error"])

    def test_no_general_simplify_for_coefficient_normalization(self):
        from unittest.mock import patch
        original = sp.simplify

        def constant_only(value, *args, **kwargs):
            self.assertFalse(getattr(value, "free_symbols", set()))
            return original(value, *args, **kwargs)

        with patch.object(sp, "simplify", constant_only):
            scores = self.metrics("1.3*s/(-s-0.45)", "-1.3*s/(s+0.45)")
        self.assertLess(scores["coefficient_error"], 1e-14)

    def test_invalid_version_and_unavailable_reference(self):
        with self.assertRaises(ValueError):
            self.metrics("s", "s", version="unknown")
        self.assertIsNone(self.metrics("s", None)["coefficient_error"])
        self.assertEqual(self.metrics("s", None)["recovery_evaluator_status"], "not_applicable")
        self.assertEqual(self.metrics("s; t", "s")["recovery_evaluator_status"], "unparsed")


if __name__ == "__main__":
    unittest.main()
