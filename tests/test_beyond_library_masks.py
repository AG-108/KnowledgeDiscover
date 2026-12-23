"""Beyond-Library ablation masks: explicit, validated, and no-op when unset."""

import numpy as np
import pytest

import run_benchmark as benchmark
from kd.model.pde_library import library_names


def test_shared_pde_library_exclusion_is_validated():
    full = library_names("compact")
    ablated = library_names("compact", exclude=("u_xx",))
    assert "u_xx" in full and "u_xx" not in ablated
    assert [n for n in full if n != "u_xx"] == ablated
    with pytest.raises(ValueError, match="not in the declared library"):
        library_names("compact", exclude=("u_xxxx",))


def test_pdefind_exclusion_requires_stridge_and_drops_column():
    from kd.model.kd_pdefind import PDEFindModel

    with pytest.raises(ValueError, match="stridge"):
        PDEFindModel(exclude_terms=("u_xx",))
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    t = np.linspace(0, 1, 40)
    u = np.exp(-0.1 * t)[None, :] * np.sin(x)[:, None]

    class Grid:
        def get_data(self):
            return {"x": x, "t": t, "usol": u}

    model = PDEFindModel(solver="stridge", derivative_order=3, threshold=1e-4,
                         stencil=7, exclude_terms=("u_xx",))
    model.fit(Grid())
    assert "u_xx" not in model._feature_names
    baseline = PDEFindModel(solver="stridge", derivative_order=3, threshold=1e-4, stencil=7)
    baseline.fit(Grid())
    assert "u_xx" in baseline._feature_names


def test_wsindy_exclusion_of_weak_pairs():
    from kd.model.kd_wsindy import WSINDyPDEModel

    model = WSINDyPDEModel(polynomial_degree=3, max_derivative=3, exclude_terms=[(3, 0)])
    terms = model._library_terms()
    assert (3, 0) not in terms and (1, 2) in terms
    native = WSINDyPDEModel(polynomial_degree=3, max_derivative=3)._library_terms()
    assert [term for term in native if term != (3, 0)] == terms
    with pytest.raises(ValueError, match="not in the declared library"):
        WSINDyPDEModel(polynomial_degree=2, max_derivative=3, exclude_terms=[(3, 0)])._library_terms()


def test_sindy_tabular_exclusion_drops_true_column_only():
    from kd.model.kd_sindy import SINDyModel

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 2))
    y = -0.08 * X[:, 1] - 1.44 * np.sin(X[:, 0])
    full = SINDyModel(feature_library="poly_trig", threshold=0.01).fit(X, y, ["theta", "v"])
    ablated = SINDyModel(feature_library="poly_trig", threshold=0.01,
                         exclude_terms=("sin(theta)",)).fit(X, y, ["theta", "v"])
    assert "sin(theta)" in full.feature_names_
    assert "sin(theta)" not in ablated.feature_names_
    assert len(ablated.feature_names_) == len(full.feature_names_) - 1
    with pytest.raises(ValueError, match="not in the declared library"):
        SINDyModel(feature_library="polynomial", exclude_terms=("sin(theta)",)).fit(X, y, ["theta", "v"])


def test_declared_grammar_exclusion_applies_to_every_compositional_method():
    metadata = {"benchmark_function_set": ["add", "sub", "mul", "div", "sin", "cos", "exp", "log", "const"]}
    for model_name, key in (("gplearn", "function_set"), ("dso", "function_set"),
                            ("pysr", "unary_operators"), ("dscv", "unary_operators")):
        params = {"use_dataset_function_set": True, "excluded_operations": ["sin"]}
        resolved = benchmark._dataset_search_space(params, metadata, model_name)
        assert "sin" not in resolved[key] and "cos" in resolved[key], model_name
        assert "excluded_operations" not in resolved
        default = benchmark._dataset_search_space({"use_dataset_function_set": True}, metadata, model_name)
        assert "sin" in default[key]
    with pytest.raises(ValueError, match="not in the declared grammar"):
        benchmark._dataset_search_space(
            {"use_dataset_function_set": True, "excluded_operations": ["sqrt"]}, metadata, "pysr")


def test_explicit_operator_list_exclusion_for_pde_discover():
    params = {"binary_operators": ["add", "mul", "div", "diff", "diff2", "diff3"],
              "unary_operators": ["n2", "n3"]}
    out = benchmark._exclude_operator_tokens(params, ("n3",))
    assert out["unary_operators"] == ["n2"] and params["unary_operators"] == ["n2", "n3"]
    with pytest.raises(ValueError, match="not in the method's operator lists"):
        benchmark._exclude_operator_tokens(params, ("sin",))


def test_sga_grammar_exclusion_removes_operator_everywhere():
    from kd.model.sga.sgapde.config import SolverConfig
    from kd.model.sga.sgapde.context import ProblemContext

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    t = np.linspace(0, 1, 30)
    u = np.exp(-0.1 * t)[None, :] * np.sin(x)[:, None]

    def context(**kwargs):
        config = SolverConfig(problem_name="custom", u_data=u, x_data=x, t_data=t,
                              division_mode="strict", **kwargs)
        return ProblemContext(config)

    native = context()
    ablated = context(excluded_operators=("d^2",), excluded_terminals=("ux",))
    for table in ("ALL", "OPS", "ROOT", "OP2"):
        assert "d^2" in set(getattr(native, table)[:, 0])
        assert "d^2" not in set(getattr(ablated, table)[:, 0])
    assert "ux" in set(native.VARS[:, 0]) and "ux" not in set(ablated.VARS[:, 0])
    assert "d" in set(ablated.OPS[:, 0])
    with pytest.raises(ValueError, match="unknown"):
        context(excluded_operators=("d^3",))


def test_sga_mutation_skips_the_only_unary_operator_and_visits_child(monkeypatch):
    from kd.model.sga.sgapde.config import SolverConfig
    from kd.model.sga.sgapde.context import ProblemContext
    from kd.model.sga.sgapde.tree import Tree

    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    t = np.linspace(0, 1, 30)
    cfg = SolverConfig(problem_name="custom", x_data=x, t_data=t,
                       u_data=np.sin(x[:, None] - t), excluded_operators=("^3",))
    context = ProblemContext(cfg)
    assert list(context.OP1[:, 0]) == ["^2"]
    # Force the previously stuck tree. Bound the draws so a regression fails fast.
    context.ROOT = context.OPS = context.OP1
    draws = iter([0, 0, 0, 1])
    monkeypatch.setattr(np.random, "randint", lambda *args: next(draws))
    monkeypatch.setattr(np.random, "random", lambda: 0.5)
    monkeypatch.setattr(np.random, "choice", lambda *args, **kwargs: False)
    tree = Tree(context, 3, 0.0)
    assert tree.preorder == "^2 ^2 u"
    tree.mutate(context, 1.0)
    assert tree.preorder == "^2 ^2 x"


@pytest.mark.parametrize("found,truth,names,expected", [
    ("(0.998789844847)*(v)", "v", ["theta", "v"], 1),
    ("-0.0801*v - 1.4405*cos(theta - 1.5707963)", "-0.08*v - 1.44*sin(theta)", ["theta", "v"], 1),
    ("1.1090*exp(0.5*log(x1))", "sqrt(1.23*x1)", ["x1"], 1),
    ("2.7*exp(x2*log(x1))", "2.7*pow(x1,x2)", ["x1", "x2"], 1),
    ("(-1.42890634497)*(sin(theta))", "-0.08*v - 1.44*sin(theta)", ["theta", "v"], 0),   # missing term
    ("-0.08*v - 1.44*sin(theta) + 0.01*theta", "-0.08*v - 1.44*sin(theta)", ["theta", "v"], 0),  # spurious
    ("cos(1.5*x1 - 1.4)*cos(0.5*x2)", "sin(1.5*x1)*cos(0.5*x2)", ["x1", "x2"], 0),  # phase off by >5%
])
def test_rewrite_tolerant_recovery(found, truth, names, expected):
    from kd.evaluation.rewrite_recovery import rewrite_tolerant_recovery

    result = rewrite_tolerant_recovery(found, truth, names)
    assert result["rewrite_recovery_status"] == "evaluated_sampled"
    assert result["rewrite_recovery"] == expected
