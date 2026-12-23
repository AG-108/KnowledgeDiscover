"""Unified dataset catalog, keyed by reproducible benchmark name."""

from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

from ._advanced import EVOLUTION_SPECS, STEADY_SPECS, load_evolution, load_steady
from ._base import (
    _CYT_CASE_ALIASES,
    _VGS_CASE_CONFIG,
    load_ball_drop_dataset,
    load_cyt_dataset,
    load_rubber_dataset,
    load_solid_dif_dataset,
    load_solid_hardening_dataset,
    load_solid_strain_stress_dataset,
    load_vgs_dataset,
    load_wake_equation,
)
from ._chromatography import NAMES as CHROMATOGRAPHY_NAMES
from ._chromatography import load_chromatography
from ._closure import load_pyqg
from ._domain import FIELD_SPECS, load_domain_field
from ._file_sr import FILE_SR_NAMES, load_file_sr
from ._fractional import FDE_PDE_SPECS, FDE_SPECS, load_fde_pde, load_fde_response
from ._green import GREEN_SPECS, load_green
from ._ode_core import SYSTEMS, generate_ode_core
from ._pdeformer_sinus import load_pdeformer_sinus_benchmark
from ._registry import PDE_REGISTRY

_WDWAKE_DIR = Path(__file__).resolve().parent / "data/wdwake"

# Kept as an inspection API; Expression1 now uses the checked evolution loader.
KNOWN_BROKEN_DATASETS = frozenset()


def _load_pde_grid(name, **kwargs):
    from . import load_pde_grid  # Defined by the package that imports this catalog.

    return load_pde_grid(name, **kwargs)


def _load_wdwake(**kwargs):
    return load_wake_equation(str(_WDWAKE_DIR), ["TI8_U.npy", "TI8_V.npy"])


def _fixed_options(load, **fixed):
    """Reject duplicate split/case options so the catalog name determines the data."""

    def loader(**kwargs):
        return load(**fixed, **kwargs)

    return loader


def _checked_loader(load, name, kind="checked"):
    def loader(**kwargs):
        if kwargs:
            raise ValueError(f"Unsupported {kind} loader options: {sorted(kwargs)}")
        return load(name)

    return loader


DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {}

for _name in PDE_REGISTRY:
    if _name in KNOWN_BROKEN_DATASETS or _name in EVOLUTION_SPECS:
        continue
    DATASET_REGISTRY[_name] = {"category": "pde", "loader": partial(_load_pde_grid, _name)}

for _name, _spec in FIELD_SPECS.items():
    DATASET_REGISTRY[_name] = {
        "category": "pde",
        "family": _spec["family"],
        "loader": _checked_loader(load_domain_field, _name, "field"),
    }

for _name in CHROMATOGRAPHY_NAMES:
    DATASET_REGISTRY[_name] = {
        "category": "regression",
        "family": "chromatography",
        "opt_in": True,
        "loader": partial(load_chromatography, _name),
    }

DATASET_REGISTRY["wdwake"] = {"category": "pde", "loader": _load_wdwake}
DATASET_REGISTRY["ball_drop"] = {"category": "ode", "loader": load_ball_drop_dataset}

for _system, _spec in SYSTEMS.items():
    DATASET_REGISTRY[f"ode_core_{_system}"] = {
        "category": "ode",
        "family": _spec["category"],
        "loader": partial(generate_ode_core, _system),
    }

for _split in ("train", "test"):
    DATASET_REGISTRY[f"rubber_{_split}"] = {
        "category": "regression",
        "loader": _fixed_options(load_rubber_dataset, split=_split),
    }

for _alias in _CYT_CASE_ALIASES:
    DATASET_REGISTRY[f"cyt_{_alias}"] = {
        "category": "regression",
        "loader": _fixed_options(load_cyt_dataset, case=_alias),
    }

DATASET_REGISTRY["solid_dif"] = {"category": "regression", "loader": load_solid_dif_dataset}
DATASET_REGISTRY["solid_strain_stress"] = {
    "category": "regression",
    "loader": load_solid_strain_stress_dataset,
}
DATASET_REGISTRY["solid_hardening"] = {
    "category": "regression",
    "loader": load_solid_hardening_dataset,
}

for _case, _window in _VGS_CASE_CONFIG:
    DATASET_REGISTRY[f"vgs_{_case}_{_window}"] = {
        "category": "pde",
        "loader": _fixed_options(load_vgs_dataset, case=_case, window=_window),
    }

DATASET_REGISTRY["pdeformer_sinus"] = {"category": "pde", "loader": load_pdeformer_sinus_benchmark}

for _name in EVOLUTION_SPECS:
    DATASET_REGISTRY[_name] = {"category": "pde", "loader": _checked_loader(load_evolution, _name)}
for _name in STEADY_SPECS:
    DATASET_REGISTRY[_name] = {
        "category": "steady_pde",
        "loader": _checked_loader(load_steady, _name),
    }

for _name in FDE_SPECS:
    DATASET_REGISTRY[_name] = {
        "category": "regression",
        "family": _name,
        "loader": partial(load_fde_response, _name),
        "opt_in": True,
    }

for _name, _response in FDE_PDE_SPECS.items():
    DATASET_REGISTRY[_name] = {
        "category": "pde",
        "family": _response,
        "loader": partial(load_fde_pde, _name),
        "opt_in": True,
    }

for _name, _spec in GREEN_SPECS.items():
    DATASET_REGISTRY[_name] = {
        "category": "green",
        "family": _spec["family"],
        "loader": partial(load_green, _name),
        "opt_in": True,
    }

for _label in FILE_SR_NAMES:
    _name = "dso_file_" + _label
    DATASET_REGISTRY[_name] = {
        "category": "regression",
        "family": "DSO_file_" + _label.split("-")[0],
        "loader": partial(load_file_sr, _name),
        "opt_in": True,
    }

DATASET_REGISTRY["pyqg_subgrid"] = {
    "category": "regression",
    "family": "pyqg",
    "loader": load_pyqg,
    "opt_in": True,
}


def _entry(name: str):
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset: {name!r}. Available datasets: {sorted(DATASET_REGISTRY)}"
        )
    return DATASET_REGISTRY[name]


def load_dataset(name: str, **kwargs) -> Any:
    """Forward options to the named loader.

    Returns a single dataset except for ``pdeformer_sinus``, which generates
    a list of ``GridPDEDataset`` instances (one per requested PDE).
    """
    if name in KNOWN_BROKEN_DATASETS:
        raise ValueError(
            f"Dataset {name!r} is known to be broken and excluded from the unified "
            f"catalog (see KNOWN_BROKEN_DATASETS in kd.dataset._catalog for details)."
        )
    return _entry(name)["loader"](**kwargs)


def list_datasets(category: Optional[str] = None) -> List[str]:
    """List registered names in sorted order, optionally filtered by category."""
    if category is None:
        return sorted(DATASET_REGISTRY)
    return sorted(n for n, info in DATASET_REGISTRY.items() if info["category"] == category)


def get_dataset_category(name: str) -> str:
    """Return the task category for a registered dataset name."""
    return _entry(name)["category"]
