import numpy as np
from _common import bootstrap_project_root

bootstrap_project_root()

from kd.dataset import load_dataset
from kd.model.kd_pdenet import PDENetModel

dataset = load_dataset("wdwake")

model = PDENetModel(
    derivative_order=3,
    threshold=5,
    alpha=1e-5,
    max_iter=500,
    device="cuda:0",
    dtype="double",
    steps=1,
    batch_size=8,
)

model.fit(dataset)
model.print_model()

U0 = dataset.usol[:, :, :, 50]  # (C, Nx, Ny)
dt = dataset.t[51] - dataset.t[50]
U1_pred = model.predict(U0, dt)  # (C, Nx, Ny)

U1_true = dataset.usol[:, :, :, 51]
mse = np.mean((U1_pred - U1_true) ** 2)
print(f"One-step forecast MSE: {mse:.6e}")
