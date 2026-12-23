"""Frozen public observation-noise intervention; never alters held-out arrays."""
import copy
import hashlib
import json

import numpy as np

VERSION = "training-observation-gaussian-v1"


def array_hash(value):
    array = np.ascontiguousarray(value)
    header = json.dumps([array.dtype.str, list(array.shape)], separators=(",", ":")).encode()
    return hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest()


def configuration(case):
    value = case.get("noise_intervention")
    if value is None:
        return None
    if value.get("version") != VERSION:
        raise ValueError("Unknown noise intervention version")
    fraction = float(value["fraction"])
    if fraction not in (0.0, 0.01, 0.05, 0.1):
        raise ValueError("Noise fraction outside frozen grid")
    return value


def generator(case, role):
    dataset_key = np.frombuffer(hashlib.sha256(case["dataset"].encode()).digest()[:16], dtype="<u4").tolist()
    words = [20261113, 331, int(case["seed"]), int(role), *dataset_key]
    return np.random.default_rng(np.random.SeedSequence(words)), words


def perturb(clean, case, *, component_axis=None, role=0):
    clean = np.asarray(clean)
    if not np.isfinite(clean).all():
        raise ValueError("Noise requires finite observations")
    config = configuration(case)
    fraction = float(config["fraction"])
    axes = tuple(i for i in range(clean.ndim) if i != component_axis)
    scale = np.std(clean, axis=axes, keepdims=True, ddof=0, dtype=np.float64)
    rng, words = generator(case, role)
    unit_noise = rng.standard_normal(clean.shape)
    observed = clean.copy() if fraction == 0 else clean + fraction * scale * unit_noise
    return observed, {
        "version": VERSION, "fraction": fraction, "seed_words": words,
        "scale_definition": "population std of clean training observations only, separately per state/response; constant channels receive zero noise",
        "scale": scale.reshape(-1).tolist(), "unit_noise_sha256": array_hash(unit_noise),
        "clean_observations_sha256": array_hash(clean), "noisy_observations_sha256": array_hash(observed),
        "zero_variance_channels": int(np.count_nonzero(scale == 0)),
    }


def finish_evidence(evidence, case):
    value = copy.deepcopy(evidence)
    value["input_hash"] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    expected = configuration(case).get("expected_input_hash")
    if expected is not None and expected != value["input_hash"]:
        raise ValueError("Noise input hash differs from frozen preflight evidence")
    return value


def ode_observations(trajectories, train_ids, case):
    if configuration(case) is None:
        return trajectories, None
    ids = list(map(int, train_ids))
    train = np.concatenate([trajectories[i]["state"] for i in ids], axis=1)
    observed, evidence = perturb(train, case, component_axis=0, role=1)
    result = copy.deepcopy(trajectories)
    cursor = 0
    for i in ids:
        result[i] = dict(trajectories[i])
        n = trajectories[i]["state"].shape[1]
        result[i]["state"] = observed[:, cursor:cursor+n].copy()
        cursor += n
    evidence.update(kind="ode_state_before_differentiation", train_trajectory_ids=[trajectories[i]["id"] for i in ids],
        test_trajectory_observation_hashes={t["id"]: array_hash(t["state"]) for i, t in enumerate(trajectories) if i not in ids},
        trajectory_time_hashes={t["id"]: array_hash(t["t"]) for t in trajectories})
    return result, evidence


def regression_evidence(X_train, y_train, X_test, y_test, case, existing=None):
    if configuration(case) is None:
        return y_train, None
    if case["task"] == "sr":
        y_train, evidence = perturb(y_train, case, component_axis=1, role=2)
        evidence["kind"] = "algebraic_training_response_only"
    elif case["task"] == "ode" and existing is not None:
        evidence = copy.deepcopy(existing)
    else:
        raise ValueError("Noise regression task is outside frozen scope")
    evidence["regression_arrays"] = {name: array_hash(value) for name, value in (
        ("X_train", X_train), ("y_train", y_train), ("X_test", X_test), ("y_test", y_test))}
    return y_train, finish_evidence(evidence, case)


def pde_observations(train_dataset, evaluation_dataset, case):
    if configuration(case) is None:
        return train_dataset, None
    observed, evidence = perturb(train_dataset.usol, case, role=3)
    result = copy.deepcopy(train_dataset)
    result.usol = observed
    evidence.update(kind="pde_training_field_before_differentiation",
        train_x_sha256=array_hash(train_dataset.x), train_t_sha256=array_hash(train_dataset.t),
        public_evaluation_field_sha256=array_hash(evaluation_dataset.usol),
        public_evaluation_x_sha256=array_hash(evaluation_dataset.x), public_evaluation_t_sha256=array_hash(evaluation_dataset.t))
    return result, finish_evidence(evidence, case)
