"""Physical semantics and deployment regressions from the PDE development run."""
from types import MappingProxyType, SimpleNamespace

import pytest
import sympy as sp

from kd.model.discover.export import scalar_pde_rhs


@pytest.mark.parametrize("native,expected", [
    ("-0.65*mul(u1,diff(u1,x1))+0.07*diff2(u1,x1)", "-0.65*u*u_x+0.07*u_xx"),
    ("0.06*diff2_t(n2_t(u1),x1)", "0.12*u*u_xx+0.12*u_x**2"),
    ("diff_t(div_t(u1,x1),x1)", "u_x/x-u/x**2"),
    ("diff3_t(n2_t(u1),x1)", "2*u*u_xxx+6*u_x*u_xx"),
    ("diff_t(mul_t(x1,u1),x1)", "u+x*u_x"),
    ("u_t = 0.25*u_xx-u_x", "0.25*u_xx-u_x"),
    ("mul_t(u1,n2_t(u1))", "u**3"),
])
def test_native_export_preserves_spatial_chain_rule(native, expected):
    result = sp.sympify(scalar_pde_rhs(native).split("=", 1)[1])
    assert sp.simplify(result-sp.sympify(expected)) == 0


@pytest.mark.parametrize("native", ["div_t(u1,0)", "diff_t(u1,u1)", "unknown(u1)", "u2", "u1[0]"])
def test_native_export_rejects_undefined_semantics(native):
    with pytest.raises(ValueError):
        scalar_pde_rhs(native)


def test_nested_configuration_merge_on_python310():
    from kd.model.discover.utils import safe_merge_dicts

    base = {"prior":{"length":{"min_":3,"max_":16}}, "keep":[1]}
    update = {"prior":MappingProxyType({"length":{"max_":32}})}
    merged = safe_merge_dicts(base, update)
    assert merged["prior"]["length"] == {"min_":3,"max_":32}
    assert base["prior"]["length"]["max_"] == 16
    merged["keep"].append(2)
    assert base["keep"] == [1]


def test_runtime_preflight_requires_method_corpus(tmp_path, monkeypatch):
    from kd import benchmark_compatibility as compatibility
    from kd.benchmark_identity import METHOD_ASSETS, file_digest

    runner = SimpleNamespace(__file__=str(tmp_path/'run_benchmark.py'),
                             MODEL_CLASSES={"eqgpt":("fake.eqgpt","Model")})
    monkeypatch.setattr(compatibility.importlib, "import_module", lambda name: SimpleNamespace(Model=object))
    vocab, corpus = [tmp_path/p for p in METHOD_ASSETS['eqgpt']]
    vocab.parent.mkdir(parents=True)
    vocab.write_text('{}')
    missing = compatibility._runtime(runner, 'eqgpt', {})
    assert missing['status'] == 'error' and corpus.name in missing['error']
    corpus.write_bytes(b'fixture-corpus')
    available = compatibility._runtime(runner, 'eqgpt', {})
    assert available['status'] == 'ok'
    assert available['method_asset_sha256'][METHOD_ASSETS['eqgpt'][1]] == file_digest(corpus)
