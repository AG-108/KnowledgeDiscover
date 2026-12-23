import hashlib

import numpy as np
import pytest

import run_benchmark as benchmark
from kd.benchmark_hcg import chromatography_folds, load_instances
from kd.dataset import load_dataset
from kd.dataset._chromatography import (
    ASSETS,
    CAS,
    CC_FILES,
    CC_NAME,
    DATA_DIR,
    DESCRIPTORS,
    RF_NAME,
    SOLVENTS,
    measured_pairs,
    read_cc,
    read_rf,
)


@pytest.fixture(scope="module")
def raw():
    return read_rf(), read_cc()


@pytest.mark.parametrize("filename", ASSETS)
def test_packaged_workbook_hash(filename):
    assert hashlib.sha256((DATA_DIR / filename).read_bytes()).hexdigest() == ASSETS[filename][1]


def test_workbook_rows_boundary_and_compound_ids(raw):
    rf, cc = raw
    assert len(rf) == 4944
    assert rf["COMPOUND_ID"].nunique() == 387
    assert rf["COMPOUND_SMILES"].nunique() == 348
    assert rf["boundary_rf"].sum() == 560
    assert rf["Rf"].min() < 0 and rf["Rf"].max() > 1
    assert cc.groupby("workbook").size().to_dict() == {file: ASSETS[file][0] for file in CC_FILES.values()}
    assert cc.groupby("column").size().to_dict() == {"4g": 4475, "4g+4g": 776, "25g": 731}


def test_volumes_follow_count_and_flow_and_missing_is_preserved(raw):
    _, cc = raw
    assert cc["t1"].eq(-1).sum() == 135
    assert cc["t1"].isna().sum() == 42
    for time, target in (("t1", "V_start_ml"), ("t2", "V_end_ml")):
        valid = cc[time] > 0
        assert cc.loc[~valid, [f"{time}_minutes", target]].isna().all().all()
        minutes = cc.loc[valid, time] * 50 / (1000 * 60)
        np.testing.assert_allclose(cc.loc[valid, f"{time}_minutes"], minutes)
        np.testing.assert_allclose(cc.loc[valid, target], minutes * cc.loc[valid, "flow rate ml/min"])
    assert cc.iloc[0]["V_start_ml"] == pytest.approx(847 * 50 / (1000 * 60) * 10)


def test_pairing_uses_measured_cas_and_fraction_without_multiplying_cc_runs(raw):
    rf, cc = raw
    pairs = measured_pairs(rf, cc)
    assert len(pairs) == 962
    assert pairs["run_id"].is_unique
    assert pairs["CAS"].nunique() == 66
    assert len(pairs[["CAS", "ratio_key"]].drop_duplicates()) == 292
    assert sorted(pairs["ratio_key"].unique()) == [0, 0.5, 0.8333, 0.9524, 0.9804]
    assert pairs.groupby("column").size().to_dict() == {"4g": 781, "4g+4g": 67, "25g": 114}
    source = rf.set_index("TLC_ID").loc[pairs["TLC_ID"]]
    np.testing.assert_array_equal(source[CAS], pairs["CAS"])
    np.testing.assert_array_equal(source["Rf"], pairs["Rf"])
    np.testing.assert_allclose(source["H"], pairs["pe_fraction"], atol=1e-6)
    assert pairs["tlc_rows_per_key"].eq(2).sum() == 8
    flipped = measured_pairs(rf.iloc[::-1], cc)
    np.testing.assert_array_equal(pairs["TLC_ID"], flipped["TLC_ID"])
    assert set(pairs["run_id"].str.split(":").str[0]) == set(CC_FILES.values())


def test_hcg_uses_physical_conditions_and_never_uses_other_test_rows(monkeypatch):
    dataset = load_dataset(RF_NAME)
    catalog, _ = benchmark.dataset_catalog()
    for name in (RF_NAME, CC_NAME):
        assert catalog[name]["task"] == "sr" and catalog[name]["opt_in"]
    assert not any(key.startswith("tlc_") for key in catalog)
    [case] = benchmark.build_experiments(catalog, models=["gplearn"], datasets=[RF_NAME])
    with pytest.raises(ValueError, match="held-out physical condition"):
        benchmark._case_problems(dataset, case)
    root = DATA_DIR.parents[1]
    # GPFS assets mirror the packaged data layout.
    [(_, alternate)] = list(load_instances(RF_NAME, root, RF_NAME))
    np.testing.assert_array_equal(dataset.X, alternate.X)
    with pytest.raises(ValueError, match="No approved HCG input adapter"):
        list(load_instances(CC_NAME, root, CC_NAME))
    assert dataset.variable_names == [*SOLVENTS, *DESCRIPTORS]
    assert np.isfinite(dataset.X).all()
    folds = chromatography_folds(dataset)
    assert [fold["id"] for fold in folds] == ["max_strength_H_EA", "max_strength_DCM_MeOH"]
    condition = dataset.conditions
    for fold in folds:
        current = {**case, "hcg_fold": fold}
        [view] = benchmark._case_problems(dataset, current)
        same = condition["system"].eq(fold["system"])
        test = same & condition["strong_fraction"].eq(fold["test_strong_fraction"])
        train = same & condition["strong_fraction"].lt(fold["test_strong_fraction"])
        assert not (train & test).any()
        assert view["target"] == "Rf"
        np.testing.assert_array_equal(view["X_train"], dataset.X[train])
        np.testing.assert_array_equal(view["X_test"], dataset.X[test])
        assert view["y_test"].size >= 3 and view["y_test"].var() > 0
        assert view["ground_truth"] is None
        assert view["metadata"]["test_targets_are_for_scoring_only"]
        changed_y = dataset.y.copy()
        changed_y[test] += 1
        with monkeypatch.context() as state:
            state.setattr(dataset, "y", changed_y)
            [changed] = benchmark._case_problems(dataset, current)
        np.testing.assert_array_equal(view["X_train"], changed["X_train"])
        np.testing.assert_array_equal(view["y_train"], changed["y_train"])
