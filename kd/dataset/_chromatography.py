"""Measured chromatography observations and their source row identities."""

import hashlib
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ._base import TabularRegressionDataset

SOURCE_REVISION = "b5cdde0e6af071e522338741b03139b7a8115782"
SOURCE_URL = "https://github.com/woshixuhao/Discovery_of_column_chromatography"
DATA_DIR = Path(__file__).resolve().parent / "data" / "chromatography"
RF_NAME = "chromatography_rf"
CC_NAME = "chromatography_cc"
TARGETS = {RF_NAME: ("Rf",), CC_NAME: ("V_start_ml", "V_end_ml")}
NAMES = tuple(TARGETS)
RF_FILE = "TLC_dataset.xlsx"
CC_FILES = {
    "4g": "dataset_1013.xlsx",
    "4g+4g": "dataset_4+4g_1020.xlsx",
    "25g": "dataset_25g_1218.xlsx",
}
ASSETS = {
    RF_FILE: (4944, "de37cf3656632b474d50fe51b73588309e8a3da7971974b2dd343958c1f386a5"),
    CC_FILES["4g"]: (4998, "b4290948590dcffda5237497b92dabdcf763a69c16ebf862a50a170c3c3cf4b1"),
    CC_FILES["4g+4g"]: (456, "310b1e1a7155e570d718056614592adf8a7cf66b6c641edb7a33df938915a9df"),
    CC_FILES["25g"]: (528, "36a38755dcec62fa2ed5df2f1884c69806850f8802de673cb4254e5dc5b07d43"),
}
SOLVENTS = ("H", "EA", "DCM", "MeOH", "Et2O")
DESCRIPTORS = ("TPSA", "LogP", "HBD", "HBA", "MW", "nROTB")
CAS = "COMPOUND_CAS.NO"
MINUTES_PER_TICK = 50 / (1000 * 60)
CC_RUN_FIELDS = ("CAS", "name", "purity", "density g/ml", "V/ul", "loading solvent",
                 "loading volume/ul", "PE/EA", "flow rate ml/min", "column_specs", "t1", "t2", "smiles")


def source_files(name):
    return (RF_FILE,) if name == RF_NAME else (RF_FILE, *CC_FILES.values())


def source_evidence(name):
    return {
        "source_status": "upstream_byte_verified",
        "reference_status": ("theoretical_competitive_adsorption_approximation" if name == RF_NAME
                             else "published_empirical_proxy_aggregate_comparator"),
        "url": SOURCE_URL,
        "revision": SOURCE_REVISION,
        "repository_license": "Apache-2.0",
        "asset_sha256": {filename: ASSETS[filename][1] for filename in source_files(name)},
    }


def _read_workbook(directory, filename):
    expected_rows, expected_hash = ASSETS[filename]
    data = (directory / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"source_blocked: chromatography SHA256 changed for {filename}")
    frame = pd.read_excel(io.BytesIO(data), engine="openpyxl", dtype={CAS: str, "CAS": str})
    if len(frame) != expected_rows:
        raise ValueError(f"source_blocked: chromatography row count changed for {filename}")
    return frame


def read_rf(directory=DATA_DIR):
    frame = _read_workbook(Path(directory), RF_FILE)
    fractions = frame.loc[:, list(SOLVENTS)].to_numpy(dtype=float)
    if (not np.isfinite(fractions).all() or (fractions < 0).any()
            or not np.allclose(fractions.sum(axis=1), 1, rtol=0, atol=1e-6)
            or not np.isfinite(frame["Rf"]).all() or not frame["TLC_ID"].is_unique):
        raise ValueError("Invalid TLC observation identity, fractions or Rf")
    frame["system"] = np.select(
        [frame["DCM"] + frame["MeOH"] > 0, frame["Et2O"] > 0],
        ["DCM/MeOH", "H/Et2O"],
        default="H/EA",
    )
    frame["strong_fraction"] = frame[["EA", "MeOH", "Et2O"]].sum(axis=1)
    frame["boundary_rf"] = (frame["Rf"] <= 0) | (frame["Rf"] >= 1)
    return frame


def read_cc(directory=DATA_DIR):
    runs = []
    for filename in CC_FILES.values():
        frame = _read_workbook(Path(directory), filename)
        frame["column"] = frame["column_specs"].map({f"Silica-CS {key}": key for key in CC_FILES})
        if frame["column"].isna().any():
            raise ValueError(f"Unexpected chromatography column specification in {filename}")
        frame["run_id"] = [f"{filename}:{row}" for row in range(2, len(frame) + 2)]
        frame["workbook"] = filename
        ratios = frame["PE/EA"].str.split("/", expand=True).astype(float)
        flow = frame["flow rate ml/min"].to_numpy(dtype=float)
        if ((ratios < 0).any().any() or not np.isfinite(ratios).all().all()
             or (ratios.sum(axis=1) <= 0).any() or not np.isfinite(flow).all() or (flow <= 0).any()):
            raise ValueError(f"Invalid chromatography eluent ratio or flow in {filename}")
        frame["pe_fraction"] = ratios[0] / ratios.sum(axis=1)
        for time, volume in (("t1", "V_start_ml"), ("t2", "V_end_ml")):
            counts = pd.to_numeric(frame[time])
            if ((counts <= 0) & (counts != -1)).any() or np.isinf(counts).any():
                raise ValueError(f"Unexpected {time} value in {filename}")
            frame[f"{time}_minutes"] = counts.where(counts > 0) * MINUTES_PER_TICK
            frame[volume] = frame[f"{time}_minutes"] * flow
        runs.append(frame)
    return pd.concat(runs, ignore_index=True)


def measured_pairs(rf, runs):
    """Match by CAS and composition, retaining one row per exact recorded CC run."""
    eligible = rf.loc[rf["system"].eq("H/EA") & rf[CAS].notna(),
                      ["TLC_ID", CAS, "H", "EA", "Rf", "boundary_rf"]].copy()
    eligible["ratio_key"] = (eligible["H"] / (eligible["H"] + eligible["EA"])).round(4)
    eligible = eligible.rename(columns={CAS: "CAS"})
    keys = ["CAS", "ratio_key"]
    eligible["tlc_rows_per_key"] = eligible.groupby(keys)["TLC_ID"].transform("size")
    eligible = eligible.sort_values("TLC_ID").drop_duplicates(keys)
    cc = runs.loc[runs["CAS"].notna() & runs["t1_minutes"].notna()].drop_duplicates(
        subset=list(CC_RUN_FIELDS)).copy()
    cc["ratio_key"] = cc["pe_fraction"].round(4)
    return cc.merge(eligible.drop(columns=["H", "EA"]), on=keys, validate="many_to_one", sort=False)


@lru_cache(maxsize=None)
def _molecular_descriptors(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid measured TLC SMILES: {smiles!r}")
    return (Descriptors.TPSA(mol), Descriptors.MolLogP(mol), Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol), Descriptors.ExactMolWt(mol),
            Descriptors.NumRotatableBonds(mol))


def load_chromatography(name, *, root=None):
    """Load fixed measured observations. HCG assigns the train and test conditions."""
    if name not in NAMES:
        raise ValueError(f"Unknown chromatography task {name!r}")
    directory = DATA_DIR if root is None else Path(root) / "data" / "chromatography"
    rf = read_rf(directory)
    if name == RF_NAME:
        from rdkit import __version__ as descriptor_version

        features = [*SOLVENTS, *DESCRIPTORS]
        descriptors = np.asarray([_molecular_descriptors(s) for s in rf["COMPOUND_SMILES"]])
        X = np.column_stack((rf.loc[:, list(SOLVENTS)].to_numpy(dtype=float), descriptors))
        dataset = TabularRegressionDataset(name, X, rf["Rf"], variable_names=features)
        dataset.conditions = rf[["TLC_ID", "system", "strong_fraction", "boundary_rf"]].copy()
        dataset.protocol_metadata = {"boundary_policy": "retain_raw_and_flag", "rdkit_version": descriptor_version}
    else:
        pairs = measured_pairs(rf, read_cc(directory))
        features = ["Rf", "pe_fraction"]
        dataset = TabularRegressionDataset(name, pairs[features], pairs["V_start_ml"], variable_names=features)
        dataset.end_volume = pairs["V_end_ml"].to_numpy(dtype=float)
        dataset.conditions = pairs[["run_id", "TLC_ID", "CAS", "ratio_key", "column", "boundary_rf"]].copy()
        dataset.protocol_metadata = {"mobile_phase_pairing_assumption": "n-hexane approximately petroleum ether"}
    dataset.target_name = TARGETS[name][0]
    dataset.protocol_metadata["source_evidence"] = source_evidence(name)
    return dataset
