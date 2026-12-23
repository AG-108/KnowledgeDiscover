"""Project one WaveBreaking point cloud and fit DISCOVER on the resulting grid.

This standalone demo uses relative coordinates and NumPy gradients. The
benchmark uses its own split and derivative protocol.
"""

import pickle
from pathlib import Path

import numpy as np
from _common import bootstrap_project_root

root = Path(bootstrap_project_root())

from kd.data import RegularData
from kd.dataset._domain import point_cloud_to_regular_grid
from kd.model import KD_DSCV


def main():
    with (root / "kd/dataset/data/wave_breaking/WaveBreaking.pkl").open("rb") as stream:
        points = pickle.load(stream)["L_G2Tp12A080_broad"]
    t, x, values = point_cloud_to_regular_grid(points)
    dx, dt = float(x[1] - x[0]), float(t[1] - t[0])
    u = values.T.copy()
    name = "wave_breaking_L_G2Tp12A080"
    data = RegularData(name)
    data.data = {
        "u": u,
        "X": [np.arange(len(x), dtype=float).reshape(-1, 1) * dx],
        "t": np.arange(len(t), dtype=float).reshape(-1, 1) * dt,
        "ut": np.gradient(u, dt, axis=1),
        "n_input_dim": 1,
        "sym_true": "",
    }
    model = KD_DSCV(
        binary_operators=["add", "sub", "mul"],
        unary_operators=["n2"],
        n_samples_per_batch=1000,
        n_iterations=50,
        seed=42,
    )

    model.data_class = data
    model.dataset = name
    model.config_task.update(task_type="pde", dataset=name, metric="pde_reward", metric_params=[0.01])
    model.setup()
    print(model.train(n_epochs=10, verbose=True))


if __name__ == "__main__":
    main()
