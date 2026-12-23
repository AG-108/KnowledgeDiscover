"""Package original training MAT arrays plus frozen, separately generated tests."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from kd.benchmark_identity import file_digest
from kd.dataset._green import GREEN_SPECS, load_green
from scripts.generate_green_independent import OPERATORS, VERSION, SEEDS


def package(generated, output, source):
    output.mkdir(parents=True, exist_ok=False)
    index = {}
    for family in OPERATORS:
        name = "green_"+family
        raw_path = source/GREEN_SPECS[name]["path"]
        original = load_green(name, root=source)
        npz_path = generated/(family+".npz")
        manifest = json.loads((generated/(family+".json")).read_text())
        npz_sha = file_digest(npz_path)
        if (manifest["npz_sha256"] != npz_sha or manifest["version"] != VERSION
                or manifest["seed"] != SEEDS[family] or manifest["family"] != family):
            raise ValueError("Generation identity mismatch")
        fresh = np.load(npz_path, allow_pickle=False)
        if (not np.allclose(original.x, fresh["X"], atol=1e-14, rtol=0)
                or not np.allclose(original.xi, fresh["Y"], atol=1e-14, rtol=0)
                or not np.allclose(original.u_hom, fresh["U_hom"], atol=1e-8, rtol=0)):
            raise ValueError("Original training and new test coordinate/baseline mismatch")
        manifest = {**manifest, "original_mat_sha256": file_digest(raw_path),
                    "max_hom_difference": float(np.max(abs(original.u_hom-fresh["U_hom"]))),
                    "coordinate_policy": "original axes retained; new axes independently agree within 1e-14",
                    "baseline_policy": "original observed baseline retained; new independently solved baseline agrees within 1e-8; no response adjustment"}
        data = {k:v for k,v in loadmat(raw_path).items() if not k.startswith("__")}
        data.update(IndependentF=fresh["F"], IndependentU=fresh["U"], IndependentManifestJSON=json.dumps(manifest))
        target = output/GREEN_SPECS[name]["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        savemat(target, data, do_compression=True)
        loaded = load_green(name, root=output, independent_test=True)
        np.testing.assert_array_equal(loaded.original.F, original.F)
        np.testing.assert_array_equal(loaded.original.U, original.U)
        np.testing.assert_array_equal(loaded.U[:,100:], fresh["U"])
        index[name] = {"path": str(target.relative_to(output)), "sha256": file_digest(target), "original_mat_sha256": manifest["original_mat_sha256"], "independent_npz_sha256": npz_sha, "split": loaded.split(0)}
    (output/"package_manifest.json").write_text(json.dumps(index, indent=2)+"\n")
    return index


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generated", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1]/"kd/dataset")
    a=p.parse_args();result=package(a.generated,a.output_dir,a.source)
    print(json.dumps({k:v["sha256"] for k,v in result.items()}))
