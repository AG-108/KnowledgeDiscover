"""Group-separated HCG partitions and data views, available only by opt-in."""
from __future__ import annotations

import re

import numpy as np

from kd.benchmark_noise import array_hash
from kd.dataset._chromatography import NAMES as CHROMATOGRAPHY_NAMES, RF_NAME

COMMON_GRAMMAR = ("add", "sub", "mul", "div", "sin", "cos", "exp", "log", "sqrt", "const")
SOLID = ("solid_dif", "solid_strain_stress", "solid_hardening")
CYT = ("cyt_flatplate", "cyt_naca0012")


def _rotating_groups(ordered, folds):
    return [list(ordered[index::folds]) for index in range(folds)]


def ball_id(trajectory):
    return re.sub(r"-drop[0-9]+$", "", trajectory["id"])


def ball_folds(trajectories):
    masses = {}
    for trajectory in trajectories:
        name = ball_id(trajectory)
        value = float(trajectory["params"]["mass"])
        if not np.isfinite(value) or value <= 0 or masses.setdefault(name, value) != value:
            raise ValueError(f"Invalid mass identity for {name}")
    if len(masses) < 5:
        raise ValueError("Five ball folds require at least five independently identified balls")
    ranked = sorted(masses, key=lambda name: (masses[name], name))
    return [{"id": f"ball_mass_rank_mod5_{i}", "test_groups": names}
            for i, names in enumerate(_rotating_groups(ranked, 5))]


def solid_folds(rates, *, dif=False):
    ordered = np.unique(np.asarray(rates, dtype=float))
    if not np.isfinite(ordered).all():
        raise ValueError("Strain rate groups must be finite")
    if len(ordered) < 2:
        return []
    groups = [{"id": "highest_rate_extrapolation", "test_groups": [float(ordered[-1])],
               "extrapolation": True}]
    if not dif:
        remaining = ordered[:-1].tolist()
        groups.extend({"id": f"other_rate_{index}", "test_groups": values, "extrapolation": False}
                      for index, values in enumerate(_rotating_groups(remaining, min(4, len(remaining)))))
    return groups


def cyt_folds(groups):
    block_ids = np.unique(groups).tolist()
    if block_ids != list(range(16)):
        raise ValueError("CYT expected the sixteen coordinate-only regions")
    # Preserve contiguous blocks in their recursive partition order.
    return [{"id": f"spatial_regions_{i}", "test_groups": batch.tolist()}
            for i, batch in enumerate(np.array_split(block_ids, 5))]


def pyqg_folds():
    return [{"id": f"train_run{train}_test_run{1-train}", "train_run": train, "test_run": 1-train}
            for train in (0, 1)]


def chromatography_folds(dataset):
    if dataset.name != RF_NAME:
        raise ValueError(f"No approved HCG fold for {dataset.name}")
    conditions = dataset.conditions
    folds = []
    for system in ("H/EA", "DCM/MeOH"):
        maximum = float(conditions.loc[conditions["system"].eq(system), "strong_fraction"].max())
        folds.append({"id": f"max_strength_{system.replace('/', '_')}", "system": system,
                      "test_strong_fraction": maximum, "extrapolation": True})
    return folds


def chromatography_problems(dataset, fold):
    if fold not in chromatography_folds(dataset):
        raise ValueError("Unrecognized chromatography holdout definition")
    condition = dataset.conditions
    same_system = condition["system"].eq(fold["system"]).to_numpy()
    strength = condition["strong_fraction"].to_numpy()
    maximum = fold["test_strong_fraction"]
    y = dataset.y
    train_ids = np.flatnonzero(same_system & (strength < maximum) & np.isfinite(y))
    test_ids = np.flatnonzero(same_system & (strength == maximum) & np.isfinite(y))
    if len(train_ids) < 2 or len(test_ids) < 3 or np.var(y[test_ids]) <= 0:
        raise ValueError(f"insufficient_support: chromatography fold {fold['id']} target {dataset.target_name}")

    row_ids = condition["TLC_ID"]
    metadata = {
        **dataset.protocol_metadata,
        "train_source_rows_sha256": array_hash(row_ids.iloc[train_ids].to_numpy(dtype="U")),
        "test_source_rows_sha256": array_hash(row_ids.iloc[test_ids].to_numpy(dtype="U")),
        "n_train_boundary_rf": int(condition["boundary_rf"].iloc[train_ids].sum()),
        "n_test_boundary_rf": int(condition["boundary_rf"].iloc[test_ids].sum()),
    }
    yield _problem(dataset.target_name, dataset.variable_names, (dataset.X[train_ids], y[train_ids]),
                   (dataset.X[test_ids], y[test_ids]), fold, metadata)


def split_rows(groups, held_out):
    groups = np.asarray(groups)
    distinct = np.unique(groups)
    if not held_out or len(set(held_out)) != len(held_out) or not np.isin(held_out, distinct).all():
        raise ValueError("Invalid or empty held-out condition")
    is_test = np.isin(groups, held_out)
    if is_test.all():
        raise ValueError("No training conditions remain")
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def ball_indices(dataset, fold):
    return split_rows([ball_id(row) for row in dataset.trajectories], fold["test_groups"])


def load_instances(name, root, instance=None):
    from kd.dataset._base import load_ball_drop_dataset, load_cyt_dataset
    from kd.dataset._closure import load_pyqg
    from kd.dataset._domain import load_constitutive_instances

    if name in SOLID:
        yield from load_constitutive_instances(name, instances=[instance] if instance else None, root=root)
    elif name in CYT:
        yield name, load_cyt_dataset(case=name.removeprefix("cyt_"), root=root)
    elif name == "ball_drop":
        yield name, load_ball_drop_dataset(root=root)
    elif name == "pyqg_subgrid":
        yield name, load_pyqg(root=root)
    elif name == RF_NAME:
        from kd.dataset._chromatography import load_chromatography

        if instance not in (None, name):
            raise ValueError(f"Unknown HCG chromatography instance {instance}")
        yield name, load_chromatography(name, root=root)
    else:
        raise ValueError(f"No approved HCG input adapter for {name}")


def _problem(target, names, train, test, fold, metadata):
    return dict(target=target, variable_names=names, X_train=train[0], y_train=train[1],
                X_test=test[0], y_test=test[1], ground_truth=None, split=fold["id"],
                metadata={**metadata, "hcg_fold": fold, "benchmark_function_set": list(COMMON_GRAMMAR),
                          "test_targets_are_for_scoring_only": True})


def problems(dataset, case):
    from kd.dataset import ODEDataset

    fold = case["hcg_fold"]
    name = case["dataset"]
    if name in CHROMATOGRAPHY_NAMES:
        yield from chromatography_problems(dataset, fold)
        return
    if name == "pyqg_subgrid":
        from kd.evaluation.closure import problems as closure_problems

        yield from closure_problems(dataset, case)
        return
    if name == "ball_drop":
        train_ids, test_ids = ball_indices(dataset, fold)

        def samples(indices):
            output = []
            for i in indices:
                row = dataset.trajectories[i]
                subset = ODEDataset(dataset.equation_name, [row], dataset.state_vars,
                                    param_names=dataset.param_names)
                X, y, names = subset.to_regression_arrays(order=1, include_params=True)
                if len(X) < 3 or not np.all(np.diff(row["t"]) > 0):
                    raise ValueError(f"Invalid ball trajectory {row['id']}")
                output.append((X[1:-1], y[1:-1]))
            return np.vstack([item[0] for item in output]), np.vstack([item[1] for item in output]), names

        X_train, y_train, names = samples(train_ids)
        X_test, y_test, _ = samples(test_ids)
        metadata = {"train_balls": sorted({ball_id(dataset.trajectories[i]) for i in train_ids}),
                    "test_balls": sorted({ball_id(dataset.trajectories[i]) for i in test_ids}),
                    "train_trajectories": [dataset.trajectories[i]["id"] for i in train_ids],
                    "test_trajectories": [dataset.trajectories[i]["id"] for i in test_ids],
                    "derivative_split": "differentiate inside each single trajectory and trim endpoints"}
        for index, target in enumerate(dataset.state_vars):
            yield _problem(f"d({target})/dt", names, (X_train, y_train[:, index]),
                           (X_test, y_test[:, index]), fold, metadata)
        return
    train, test = split_rows(dataset.groups, fold["test_groups"])
    meta = {"train_groups": np.unique(dataset.groups[train]).tolist(),
            "test_groups": list(fold["test_groups"]),
            "train_row_ids_sha256": array_hash(train),
            "test_row_ids_sha256": array_hash(test)}
    yield _problem(dataset.target_name, dataset.variable_names,
                   (dataset.X[train], dataset.y[train]), (dataset.X[test], dataset.y[test]), fold, meta)


def _nmse(y, prediction):
    y, prediction = np.asarray(y, dtype=float).reshape(-1), np.asarray(prediction).reshape(-1)
    if y.shape != prediction.shape or np.iscomplexobj(prediction) or not np.isfinite(prediction).all():
        return None, "invalid_prediction"
    with np.errstate(over="ignore", invalid="ignore"):
        denominator = float(np.sum((y - y.mean()) ** 2))
        numerator = float(np.sum((prediction - y) ** 2))
    if denominator == 0:
        return None, "zero_target_variance"
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return None, "nonfinite_metric"
    return numerator / denominator, "ok"


def score(problem, predict, *, derived_test_prediction=None):
    """Post-fit evaluation of one frozen predictor; never passes y to it."""
    def visit(side, previous=None):
        try:
            prediction = predict(problem[f"X_{side}"]) if previous is None else previous
        except Exception as exc:
            return None, f"predict_failed:{type(exc).__name__}"
        return _nmse(problem[f"y_{side}"], prediction)

    fit, fit_status = visit("train")
    ood, ood_status = visit("test", derived_test_prediction)
    ratio = ood / fit if ood is not None and fit is not None and fit > 0 else None
    return {"hcg_nmse_fit": fit, "hcg_nmse_ood": ood, "hcg_nmse_ood_over_fit": ratio,
            "hcg_nmse_fit_status": fit_status, "hcg_nmse_ood_status": ood_status,
            "hcg_ratio_status": "ok" if ratio is not None else "undefined",
            "hcg_fold": problem["metadata"]["hcg_fold"]}
