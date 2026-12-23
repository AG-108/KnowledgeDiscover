"""Fresh test-only Green pairs; explicit Python adaptation, not Chebfun output.

Conditions follow the pinned GreenLearning generator. The GP uses a Nyström
approximation and the BVP uses Chebyshev collocation, checked with solve_bvp.
No retained forcing/response or exact Green kernel enters generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve

VERSION = "green-independent-python-collocation-v1"
OPERATORS = {
    "laplace": (-1., 0., 0., (0., 0.)),
    "negative_helmholtz": (1., 0., -64., (0., 0.)),
    "helmholtz": (1., 0., 9., (0., 0.)),
    "periodic_helmholtz": (1., 0., 9., "periodic"),
    "advection": (.25, 1., 1., (1., -2.)),
    "jump_green": (.2, 1., 0., "jump_at_0.7"),
}
SEEDS = dict(zip(OPERATORS, range(88451, 88457)))
CRITERIA = {
    "collocation_orders": [128, 256],
    "mesh_relative_max_error": 1e-7,
    "independent_relative_max_error": 1e-7,
    "independent_columns": [0, 37, 99],
    "solve_bvp_tolerance": 1e-9,
    "boundary_relative_max_error": 1e-8,
    "gp_inducing_points": 256,
    "gp_relative_eigenvalue_cutoff": 1e-13,
    "gp_covariance_max_error": 1e-10,
}


class GaussianForcings:
    def __init__(self, seed, *, periodic=False, count=100):
        self.z = np.linspace(0, 1, CRITERIA["gp_inducing_points"])
        self.periodic = periodic
        cov = self.covariance(self.z, self.z)
        values, vectors = np.linalg.eigh(cov)
        if values[0] < -1e-10:
            raise ValueError("GP covariance is not positive semidefinite")
        keep = values > values[-1] * CRITERIA["gp_relative_eigenvalue_cutoff"]
        self.basis = vectors[:, keep] / np.sqrt(values[keep])
        self.normal_draws = np.random.Generator(np.random.PCG64(seed)).standard_normal((sum(keep), count))
        self.coefficients = self.basis @ self.normal_draws
        self.rank = int(sum(keep))
        approx = cov @ self.basis
        self.covariance_error = float(np.max(np.abs(approx @ approx.T - cov)))
        if self.covariance_error > CRITERIA["gp_covariance_max_error"]:
            raise ValueError("GP approximation failed covariance check")

    def covariance(self, x, y):
        delta = np.asarray(x)[:, None] - np.asarray(y)[None, :]
        return np.exp(-2 * np.sin(np.pi * delta)**2 / .2**2) if self.periodic else np.exp(-delta**2 / (2*.03**2))

    def __call__(self, x):
        return self.covariance(np.asarray(x), self.z) @ self.coefficients


def chebyshev(order, left=0., right=1.):
    j = np.arange(order+1)
    x = left + (right-left)*(1 - np.cos(np.pi*j/order))/2
    c = (-1.)**j
    c[[0, -1]] *= 2
    delta = x[:, None] - x[None, :]
    D = (c[:, None]/c[None, :]) / (delta + np.eye(order+1))
    np.fill_diagonal(D, 0)
    D -= np.diag(D.sum(axis=1))
    return x, D, 1/c


def interpolate(x, values, points, weights):
    delta = np.asarray(points)[:, None] - x
    exact = abs(delta) < 1e-14
    ratio = weights[None, :] / np.where(exact, 1., delta)
    matrix = ratio/ratio.sum(axis=1, keepdims=True)
    rows = np.flatnonzero(exact.any(axis=1))
    matrix[rows] = exact[rows]/exact[rows].sum(axis=1, keepdims=True)
    return matrix @ values


def panels(family):
    if family == "jump_green":
        return [(0., .7, (0., 2.)), (.7, 1., (1., 0.))]
    return [(0., 1., OPERATORS[family][3])]


def collocation(family, forcing, points, order):
    a, b, c, _ = OPERATORS[family]
    output = np.empty((len(points), 101))  # Last column: zero-forcing baseline.
    defects = []
    for left, right, boundary in panels(family):
        x, D, w = chebyshev(order, left, right)
        matrix = a*D@D + b*D + c*np.eye(len(x))
        rhs = np.column_stack((forcing(x), np.zeros(len(x))))
        if boundary == "periodic":
            matrix[0] = np.eye(len(x))[0] - np.eye(len(x))[-1]
            matrix[-1] = D[0] - D[-1]
            rhs[[0, -1]] = 0
        else:
            matrix[0] = np.eye(len(x))[0]
            matrix[-1] = np.eye(len(x))[-1]
            rhs[0], rhs[-1] = boundary
        values = solve(matrix, rhs, assume_a="gen")
        if boundary == "periodic":
            defect = max(np.max(abs(values[0]-values[-1])), np.max(abs((D[0]-D[-1])@values)))
        else:
            defect = max(np.max(abs(values[0]-boundary[0])), np.max(abs(values[-1]-boundary[1])))
        defects.append(float(defect))
        chosen = (points >= left) & ((points <= right) if right == 1 else (points < right))
        output[chosen] = interpolate(x, values, points[chosen], w)
    return output, max(defects)


def independent_solutions(family, forcing, points, columns):
    """Adaptive fourth-order collocation via a separate SciPy BVP implementation."""
    a, b, c, _ = OPERATORS[family]
    out = np.empty((len(points), len(columns)))
    for k, column in enumerate(columns):
        for left, right, boundary in panels(family):
            def fun(x, y):
                f = np.zeros(len(x)) if column == 100 else forcing(x)[:, column]
                return np.vstack((y[1], (f-b*y[1]-c*y[0])/a))

            def bc(ya, yb):
                return ya-yb if boundary == "periodic" else np.array([ya[0]-boundary[0], yb[0]-boundary[1]])

            x = np.linspace(left, right, 201)
            sol = solve_bvp(fun, bc, x, np.zeros((2, len(x))), tol=CRITERIA["solve_bvp_tolerance"], max_nodes=20000)
            if not sol.success:
                raise ValueError("Independent BVP check failed: " + sol.message)
            chosen = (points >= left) & ((points <= right) if right == 1 else (points < right))
            out[chosen, k] = sol.sol(points[chosen])[0]
    return out


def generate(family):
    forcing = GaussianForcings(SEEDS[family], periodic=family == "periodic_helmholtz")
    X, Y = np.linspace(0, 1, 100), np.linspace(0, 1, 200)
    coarse, bc1 = collocation(family, forcing, X, 128)
    fine, bc2 = collocation(family, forcing, X, 256)
    scale = max(float(np.max(abs(fine))), 1e-12)
    mesh_error = float(np.max(abs(fine-coarse))/scale)
    columns = CRITERIA["independent_columns"] + [100]
    independent = independent_solutions(family, forcing, X, columns)
    independent_error = float(np.max(abs(fine[:, columns]-independent))/scale)
    boundary_error = max(bc1, bc2)/scale
    if mesh_error > CRITERIA["mesh_relative_max_error"] or independent_error > CRITERIA["independent_relative_max_error"] or boundary_error > CRITERIA["boundary_relative_max_error"]:
        raise ValueError(f"Generation checks failed: {family}: mesh={mesh_error}, independent={independent_error}, boundary={boundary_error}")
    U, hom, F = fine[:, :100], fine[:, 100], forcing(Y)
    normalization = 1.
    if family in {"laplace", "negative_helmholtz", "helmholtz", "periodic_helmholtz"}:
        normalization = float(np.max(abs(U)))
        U, F = U/normalization, F/normalization
    arrays = dict(X=X, Y=Y, F=F, U=U, U_hom=hom)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite generated observations")
    manifest = dict(version=VERSION, family=family, seed=SEEDS[family], role="independent_test_only_no_selection", operator=OPERATORS[family], rng="numpy.PCG64", gp_rank=forcing.rank, gp_covariance_max_error=forcing.covariance_error, mesh_relative_max_error=mesh_error, independent_relative_max_error=independent_error, boundary_relative_max_error=boundary_error, normalization=normalization, criteria=CRITERIA, limitations=["Python numerical adaptation; not execution of MATLAB/Chebfun at 5e-13", "Nyström GP approximation; finite rank explicitly retained", "100 fresh columns form one independently generated batch; batch normalization couples columns", "Same frozen external test batch across case seeds; not five independent batches"])
    return arrays, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/"frozen_generation_protocol.json").write_text(json.dumps(dict(version=VERSION, criteria=CRITERIA, operators=OPERATORS, seeds=SEEDS), indent=2)+"\n")
    for family in OPERATORS:
        arrays, manifest = generate(family)
        path = args.output_dir/(family+".npz")
        np.savez_compressed(path, **arrays)
        manifest["npz_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (args.output_dir/(family+".json")).write_text(json.dumps(manifest, indent=2)+"\n")
        print(json.dumps({k:manifest[k] for k in ["family", "npz_sha256", "mesh_relative_max_error", "independent_relative_max_error"]}), flush=True)


if __name__ == "__main__":
    main()
