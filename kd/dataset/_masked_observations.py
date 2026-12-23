"""Source-declared missing observations on a complete Cartesian coordinate table.

The mask certifies discrete observation support, not a continuous physical domain.
No zero-valued observation is removed and no missing response is interpolated.
"""

import base64
import hashlib

import numpy as np
import pandas as pd


def masked_cartesian_observations(frame):
    """Retain finite fields; interpret only the author's explicit sentinel."""
    if list(frame.columns) != ["x", "y", "values"]:
        raise ValueError("source_blocked: masked observation columns changed")
    points = frame[["x", "y"]].to_numpy(dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("source_blocked: nonfinite mask coordinates")
    axes = [np.unique(points[:, i], return_inverse=True) for i in range(2)]
    shape = tuple(len(a) for a, _ in axes)
    if min(shape) < 5 or int(np.prod(shape)) != len(points):
        raise ValueError("source_blocked: missing Cartesian coordinate cells")
    flat = np.ravel_multi_index(tuple(index for _, index in axes), shape)
    if len(np.unique(flat)) != len(points):
        raise ValueError("source_blocked: duplicate Cartesian coordinate cells")
    missing = frame["values"].eq("Indeterminate").to_numpy()
    values = pd.to_numeric(frame["values"], errors="coerce").to_numpy(dtype=float)
    valid = ~missing
    if not np.isfinite(values[valid]).all():
        raise ValueError("source_blocked: unknown nonnumeric/missing field marker")
    if valid.sum() < 20:
        raise ValueError("insufficient_support: too few observed mask cells")
    mask = np.zeros(shape, dtype=bool)
    mask.reshape(-1)[flat] = valid
    packed = np.packbits(mask.reshape(-1), bitorder="little").tobytes()
    geometry = {
        "kind": "masked_cartesian_observations", "verified": True,
        "verification_scope": "Source-declared discrete observation support only",
        "physical_geometry_verified": False,
        "axes": [a.tolist() for a, _ in axes], "shape": list(shape),
        "validity_mask_bits": base64.b64encode(packed).decode("ascii"),
        "mask_sha256": hashlib.sha256(packed).hexdigest(), "bitorder": "little",
        "support_rule": "Every coordinate cell in the endpoint bounding rectangle must be observed",
    }
    record = {
        "protocol": "source-masked-cartesian-v1", "raw_rows": len(points),
        "observed_rows": int(valid.sum()), "unobserved_rows": int(missing.sum()),
        "source_missing_marker": "Indeterminate", "numeric_zeros_removed": 0,
        "values_modified": False, "coordinates_modified": False, "interpolated": False,
        "retained_source_row_ids_sha256": hashlib.sha256(
            np.flatnonzero(valid).astype("<i8").tobytes()
        ).hexdigest(),
        "raw_observation_coverage": float(valid.mean()),
        "physical_boundary_conditions": "unknown",
    }
    return points[valid], values[valid, None], geometry, record


def masked_rectangle_guard(geometry):
    """Compile an O(1) rectangle-occupancy check per candidate stencil segment.

    The rectangle rule is deliberately conservative: it can reject safe diagonal
    segments, but cannot cross a declared missing cell in that rectangle.
    """
    if geometry.get("kind") != "masked_cartesian_observations" or geometry.get("verified") is not True:
        raise ValueError("Unverified masked observation geometry")
    axes = [np.asarray(a, dtype=float) for a in geometry["axes"]]
    shape = tuple(geometry["shape"])
    if (len(axes) != 2 or shape != tuple(len(a) for a in axes)
            or any(len(a) < 5 or not np.isfinite(a).all() or not np.all(np.diff(a) > 0) for a in axes)
            or geometry.get("bitorder") != "little"):
        raise ValueError("Invalid masked Cartesian axes")
    packed = base64.b64decode(geometry["validity_mask_bits"], validate=True)
    size = int(np.prod(shape))
    if len(packed) != (size + 7) // 8 or hashlib.sha256(packed).hexdigest() != geometry["mask_sha256"]:
        raise ValueError("Masked observation checksum changed")
    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:size].reshape(shape)
    missing = 1 - mask.astype(np.int32)
    prefix = np.pad(missing.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def guard(origin, destinations):
        destinations = np.asarray(destinations, dtype=float)
        if destinations.ndim != 2 or destinations.shape[1] != 2 or np.asarray(origin).shape != (2,):
            raise ValueError("Masked support requires two spatial coordinates")
        points = np.vstack([origin, destinations])
        present = np.isfinite(points).all(axis=1)
        indices = []
        for i, axis in enumerate(axes):
            ids = np.searchsorted(axis, points[:, i])
            inside = ids < len(axis)
            ids = np.minimum(ids, len(axis) - 1)
            present &= inside & (axis[ids] == points[:, i])
            indices.append(ids)
        indices = np.column_stack(indices)
        lo, hi = np.minimum(indices[0], indices[1:]), np.maximum(indices[0], indices[1:])
        count = (prefix[hi[:, 0] + 1, hi[:, 1] + 1] - prefix[lo[:, 0], hi[:, 1] + 1]
                 - prefix[hi[:, 0] + 1, lo[:, 1]] + prefix[lo[:, 0], lo[:, 1]])
        return present[0] & present[1:] & (count == 0)

    return guard
