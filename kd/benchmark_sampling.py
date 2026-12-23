"""Train-only sampling and byte-verified views for the Sampling benchmark."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from kd.benchmark_noise import array_hash

VERSION = "training-sampling-v1"
ARRAY_KEYS = ("X_train", "y_train", "X_test", "y_test")
STRIDES = {"stride1": 1, "stride2": 2, "stride4": 4, "stride8": 8}


def input_directory(source_root, kind):
    """Resolve a frozen stage's inputs consistently in the controller and workers."""
    variable = {"input_views": "KD_BENCHMARK_INPUT_VIEWS", "assets": "KD_BENCHMARK_ASSETS"}[kind]
    value = os.environ.get(variable)
    if value is None:
        root = Path(source_root)
        staged = root.parent / kind
        local = root / ("results/input_views" if kind == "input_views" else "kd/dataset")
        return local if not staged.exists() and local.is_dir() else staged
    directory = Path(value)
    if not directory.is_absolute():
        raise ValueError(f"{variable} requires an absolute path because worker directories differ")
    return directory


def verify_regression_inputs(problems, expected):
    """Verify the complete fold before any target can be fitted or scored.

    TLC recorded one flat mapping. Prior and HCG use one mapping per target.
    """
    rows = list(problems)
    targets = [row["target"] for row in rows]
    if not isinstance(expected, dict) or not rows or len(set(targets)) != len(rows):
        raise ValueError("Invalid frozen regression target declaration")
    if len(rows) == 1 and expected.keys() == set(ARRAY_KEYS):
        expected = {targets[0]: expected}
    if expected.keys() != set(targets):
        raise ValueError("Regression targets differ from approved_input_sha256")
    for row in rows:
        target = row["target"]
        hashes = expected[target]
        if not isinstance(hashes, dict) or hashes.keys() != set(ARRAY_KEYS):
            raise ValueError(f"Expected four approved array hashes for {target}")
        changed = [k for k in ARRAY_KEYS if array_hash(row[k]) != hashes[k]]
        if changed:
            raise ValueError(f"Frozen regression input SHA256 mismatch for {target} ({', '.join(changed)})")
    return iter(rows)


def requires_clean_field(case):
    """A batched PDE prior/ablation must not fall back to a catalogue field."""
    return "clean_field" in case or (
        case.get("task") == "pde" and "batch" in case
        and ("prior_intervention" in case or "beyond_library_intervention" in case)
    )


def _rng(dataset, seed, role):
    words = np.frombuffer(hashlib.sha256(dataset.encode()).digest()[:16], dtype="<u4").tolist()
    return np.random.default_rng(np.random.SeedSequence([20261117, 340, seed, role, *words]))


def sr_indices(size, fraction, dataset, seed):
    if size < 3 or fraction not in (1, 0.5, 0.25, 0.1):
        raise ValueError("Invalid Sampling SR size or fraction")
    count = max(3, int(np.floor(size * fraction)))
    return np.sort(_rng(dataset, seed, 1).permutation(size)[:count])


def ode_indices(size, level, dataset, trajectory_id, seed):
    if level in STRIDES:
        return np.arange(0, size, STRIDES[level])
    if level != "irregular_match_stride4":
        raise ValueError(f"Unknown ODE Sampling level {level}")
    count = len(np.arange(0, size, 4))
    if count < 3:
        raise ValueError("Too few time points for the irregular Sampling level")
    rng = _rng(f"{dataset}|{trajectory_id}", seed, 2)
    interior = np.sort(rng.choice(np.arange(1, size - 1), count - 2, replace=False))
    return np.r_[0, interior, size - 1]


def pde_indices(size, level):
    if size < 9 or level not in ("stride1", "stride2", "stride4"):
        raise ValueError("Invalid PDE Sampling view size or level")
    common_end = ((size - 1) // 4) * 4
    return np.arange(0, common_end + 1, STRIDES[level])


def result_evidence(case):
    spec = case["sampling_intervention"]
    return {key: copy.deepcopy(spec[key]) for key in ("version", "level", "sha256", "test_sha256")}


def write_view(directory, case, level, arrays, metadata, test_keys, *, version=VERSION):
    """Write one data/level artifact shared by all selected methods."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    array_hashes = {name: array_hash(value) for name, value in arrays.items()}
    descriptor = dict(version=version, task=case["task"], dataset=case["dataset"],
                      seed=case["seed"], level=level, array_hashes=array_hashes,
                      metadata=metadata)
    filename = f"{case['task']}__{case['dataset']}__s{case['seed']}__{level}.npz"
    with (directory / filename).open("xb") as stream:
        np.savez_compressed(stream, description=np.array(json.dumps(descriptor, sort_keys=True)), **arrays)
    return dict(version=version, level=level, file=filename,
                sha256=hashlib.sha256((directory / filename).read_bytes()).hexdigest(),
                test_sha256={name: array_hashes[name] for name in test_keys})


def load_view(directory, case, *, intervention="sampling_intervention", version=VERSION):
    spec = case[intervention]
    filename = spec["file"]
    if (not filename or filename == ".." or Path(filename).name != filename
            or spec["version"] != version or case.get("noise_intervention")):
        raise ValueError("Invalid frozen Sampling input declaration")
    data = (Path(directory) / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Frozen Sampling input file SHA256 mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        description = json.loads(archive["description"].item())
        arrays = {name: archive[name] for name in archive.files if name != "description"}
    expected = {key: case[key] for key in ("task", "dataset", "seed")}
    expected.update(version=version, level=spec["level"])
    if any(description[key] != value for key, value in expected.items()):
        raise ValueError("Frozen Sampling input identity mismatch")
    actual_hashes = {name: array_hash(value) for name, value in arrays.items()}
    if actual_hashes != description["array_hashes"] or any(
            actual_hashes.get(name) != value for name, value in spec["test_sha256"].items()):
        raise ValueError("Frozen Sampling array SHA256 mismatch")
    return arrays, description["metadata"]


def _grid(info, x, t, u):
    from kd.dataset import GridPDEDataset

    domain = {"x": (float(x[0]), float(x[-1])), "t": (float(t[0]), float(t[-1]))}
    result = GridPDEDataset(info["equation_name"], None, domain, info["epi"], x=x, t=t, usol=u, legacy=True)
    for name, value in info["attributes"].items():
        setattr(result, name, value)
    return result


def clean_field_from_view(directory, case, *, version, rhs):
    """Replay a simulated clean PDE field with the method's native derivatives."""
    from kd.benchmark_preparation import prepare_pde, temporal_block_holdout

    spec = case.get("clean_field")
    batch = case.get("batch")
    if (case["task"] != "pde" or not isinstance(spec, dict) or spec.get("level") != "clean"
            or type(batch) is not int or batch < 0 or spec.get("replicate") != batch
            or case.get("seed") != 0 or case.get("hcg_fold") or case.get("sampling_intervention")
            or case.get("differentiation_intervention") or case.get("noise_intervention")):
        raise ValueError("Expected a frozen clean_field for the declared PDE batch")
    if "approved_input_sha256" in case and case["approved_input_sha256"] != {"PDE": spec["sha256"]}:
        raise ValueError("Approved PDE input differs from clean_field SHA256")
    arrays, info = load_view(directory, case, intervention="clean_field", version=version)
    replication = info["replication"]
    if (replication["index"] != batch or replication["fit_seed"] != case["seed"]
            or info["instance"] != case["dataset"] or not rhs or info["rhs"] != rhs):
        raise ValueError("Frozen PDE field identity mismatch")
    grid = _grid(info, arrays["x"], arrays["t"], arrays["u"])
    # The original preparation checked each method's temporal split against the
    # stored blocks, including the shared rollout initial frame.
    train, test, split = temporal_block_holdout(
        prepare_pde(grid, case.get("reference_adapter", case["model"])), case["run_params"]["test_size"]
    )
    if split != info["split_index"]:
        raise ValueError("Frozen PDE field split mismatch")
    for prefix, block in (("train", train), ("test", test)):
        for key, actual in (("x", block.x), (prefix + "_t", block.t), (prefix + "_u", block.usol)):
            if array_hash(actual) != array_hash(arrays[key]):
                raise ValueError(f"Frozen PDE field block mismatch for {key}")
    grid.protocol_metadata = {**getattr(grid, "protocol_metadata", {}),
                              "clean_field_sha256": spec["sha256"]}
    return info["instance"], grid


def instance_from_view(directory, case, **view_options):
    from kd.dataset import ODEDataset

    arrays, info = load_view(directory, case, **view_options)
    dataset = None
    if case["task"] == "ode":
        trajectories = [{**item, "t": arrays[f"time_{i}"], "state": arrays[f"state_{i}"]}
                        for i, item in enumerate(info["trajectories"])]
        dataset = ODEDataset(info["equation_name"], trajectories, info["state_vars"],
                             param_names=info["param_names"])
        dataset.generation_metadata = info["generation_metadata"]
        dataset.sym_true = info["sym_true"]
    elif case["task"] == "pde":
        dataset = _grid(info, arrays["x"], arrays["t"], arrays["u"])
    return info["instance"], dataset


def regression_from_view(directory, case):
    arrays, info = load_view(directory, case)
    for index, descriptor in enumerate(info["problems"]):
        problem = {**descriptor, **{key: arrays[f"{key}_{index}"] for key in ARRAY_KEYS}}
        problem["metadata"]["sampling_intervention"] = result_evidence(case)
        yield problem


def pde_from_view(directory, case, **view_options):
    arrays, info = load_view(directory, case, **view_options)
    train = _grid(info, arrays["x"], arrays["train_t"], arrays["train_u"])
    test = _grid(info, arrays["x"], arrays["test_t"], arrays["test_u"])
    return train, test, info["split_index"]
