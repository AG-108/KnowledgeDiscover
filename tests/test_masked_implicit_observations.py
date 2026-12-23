"""Mask provenance, conservative support and split isolation for implicit fields."""
import copy

import numpy as np
import pandas as pd
import pytest

import run_benchmark as runner
from kd.benchmark_capabilities import validate_pde
from kd.dataset import SteadyPDEDataset, load_dataset
from kd.dataset._derivatives import LocalPolynomial, namespace, segments_valid
from kd.dataset._masked_observations import masked_cartesian_observations, masked_rectangle_guard
from kd.evaluation.equation import prepare_views, problems, run


def frame(n=31, poisson=False):
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n + 2), indexing="ij")
    u = .7*(x*x-y*y)+.3*(x**3-3*x*y*y)+.2*(3*x*x*y-y**3)+.4*x+.5*y
    if poisson:
        u -= .25*(x*x+y*y)
    value = u.astype(object)
    value[(abs(x) < .12) & (abs(y) < .12)] = "Indeterminate"
    return pd.DataFrame({"x": x.ravel(), "y": y.ravel(), "values": value.ravel()})


def dataset(poisson=False):
    points, values, geometry, record = masked_cartesian_observations(frame(poisson=poisson))
    return SteadyPDEDataset("masked_analytic", values, points=points, geometry=geometry,
                            protocol_metadata={"observation_mask": record})


def case():
    catalog, _ = runner.dataset_catalog()
    return runner.build_experiments(catalog, models=["implicit_pde"],
                                    datasets=["laplace_smile"], profile="full")[0]


def test_only_source_missing_marker_is_removed_and_zeros_remain():
    raw = frame()
    raw.loc[0, "values"] = 0.
    raw = raw.sample(frac=1, random_state=17).reset_index(drop=True)
    points, values, geometry, record = masked_cartesian_observations(raw)
    observed = raw["values"] != "Indeterminate"
    np.testing.assert_array_equal(points, raw.loc[observed, ["x", "y"]].to_numpy())
    np.testing.assert_array_equal(values[:, 0], raw.loc[observed, "values"].to_numpy(dtype=float))
    assert (values == 0).any() and record["numeric_zeros_removed"] == 0
    assert record["raw_rows"] == record["observed_rows"] + record["unobserved_rows"]
    assert not geometry["physical_geometry_verified"] and geometry["verified"]


@pytest.mark.parametrize("change", ["unknown_marker", "blank", "infinite", "coordinate_nan", "missing_cell", "duplicate"])
def test_unknown_markers_and_invalid_coordinate_tables_fail(change):
    raw = frame()
    if change == "unknown_marker": raw.loc[0, "values"] = "not observed"
    if change == "blank": raw.loc[0, "values"] = np.nan
    if change == "infinite": raw.loc[0, "values"] = np.inf
    if change == "coordinate_nan": raw.loc[0, "x"] = np.nan
    if change == "missing_cell": raw = raw.drop(index=0)
    if change == "duplicate": raw.loc[0, ["x", "y"]] = raw.loc[1, ["x", "y"]].to_numpy()
    with pytest.raises(ValueError, match="source_blocked"):
        masked_cartesian_observations(raw)


def test_guard_rejects_stencils_across_missing_cells_and_checksum_changes():
    d = dataset()
    axis_x, axis_y = [np.asarray(a) for a in d.geometry["axes"]]
    origin = np.array([axis_x[10], axis_y[16]])
    destinations = np.array([[axis_x[20], axis_y[16]], [axis_x[9], axis_y[16]]])
    np.testing.assert_array_equal(segments_valid(origin, destinations, d.geometry), [False, True])
    broken = copy.deepcopy(d.geometry)
    broken["mask_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        masked_rectangle_guard(broken)


def test_local_polynomial_derivatives_use_only_mask_guarded_observations():
    d = dataset()
    p = LocalPolynomial(d.points, geometry=d.geometry)
    guard = masked_rectangle_guard(d.geometry)
    for index, ids in enumerate(p.neighborhoods):
        assert guard(d.points[index], d.points[ids]).all()
    ns, _ = namespace(d)
    residual = ns["u_xx"] + ns["u_yy"]
    assert np.isfinite(residual).sum() > 100
    np.testing.assert_allclose(residual[np.isfinite(residual)], 0., atol=1e-8)


def test_masked_spatial_holdout_never_borrows_test_field_values():
    d, c = dataset(), case()
    train, test, split = prepare_views(d, c)
    altered = copy.deepcopy(d)
    held = {tuple(p) for p in test.points}
    for i, p in enumerate(altered.points):
        if tuple(p) in held:
            altered.values[i] += 1e5
    train2, _, split2 = prepare_views(altered, c)
    assert split == split2
    np.testing.assert_array_equal(train.values, train2.values)
    np.testing.assert_array_equal(namespace(train)[0]["u_xx"], namespace(train2)[0]["u_xx"])


@pytest.mark.parametrize("poisson", [False, True])
def test_analytic_masked_fit_remains_observed_residual_only(poisson):
    d, c = dataset(poisson=poisson), case()
    result = run(d, next(problems(d, c)), c)
    assert result["equation_residual_nrmse"] < 1e-8
    assert result["n_train"] > 20 and result["n_test"] > 20
    assert result["prediction_status"] == "abstain" and not result["recovery_eligible"]
    expected = {"u_xx", "u_yy", "1"} if poisson else {"u_xx", "u_yy"}
    assert set(result["details"]["discovery"]["support"]) == expected


@pytest.mark.parametrize("name,raw_rows,missing", [
    ("laplace_smile", 63001, 18290), ("poisson_eitech", 161001, 112634),
])
def test_packaged_author_masked_inputs_validate_without_filling(name, raw_rows, missing):
    d = load_dataset(name)
    validate_pde(d, "implicit_pde")
    record = d.protocol_metadata["observation_mask"]
    assert record["raw_rows"] == raw_rows and record["unobserved_rows"] == missing
    assert len(d.values) == raw_rows - missing and np.isfinite(d.values).all()
    assert d.protocol_metadata["source_status"] == "upstream_byte_verified"
    assert d.protocol_metadata["boundary"] == "unknown"
    assert not record["interpolated"] and not record["values_modified"]
