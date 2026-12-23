# Dataset layout

Data lives under `data/`; maintained loaders and protocol code live beside this
README. Do not place complete method repositories or model checkpoints here.
This layout is `data-subsets-v2` (2026-10-27).

```text
kd/dataset/
├── __init__.py, _base.py, _catalog.py, ...  # public API and maintained loaders
└── data/
    ├── *.mat, *.npy, *.csv, *.txt          # packaged core fixtures and SR definitions
    ├── ball_drop/                         # workbook and ball labels
    ├── cyt/<case>/FlowFeature.dat         # two CFD cases
    ├── dso/                              # fixed regression CSVs and definitions
    ├── eqgpt/
    │   ├── <case>/                       # PDE fields and original descriptions
    │   └── handbook/                     # PDE-form workbook and vocabulary
    ├── fde/                              # observations, archive and extraction evidence
    │   └── reference/                    # coordinate-reference script
    ├── green/                            # MAT forcing/response data
    │   └── data2/                        # original second collection, including variants
    ├── pyqg/                             # two NetCDF closure runs
    ├── solid/                            # DIF, strain/stress, hardening and rubber
    ├── symbolicgpt/{configs,experiments}/ # generation settings; no observation corpus
    ├── chromatography/                   # measured TLC and column chromatography workbooks
    ├── vgs/                              # four gravity-current fields
    ├── wave_breaking/WaveBreaking.pkl
    └── wdwake/                           # U/V observations
```

The `handbook/` directory is a sibling of EqGPT's case directories. Original
filenames, train/test partitions and bytes remain unchanged. `green/data2/`
keeps its original collection label because it contains both canonical inputs
and unresolved/noisy variants. Scientific data must not be deduplicated by name.

The small fixtures directly inside `data/` remain packaged. Optional source
subdirectories are local assets excluded from Git and from package-data globs.
Their READMEs, licenses and descriptions stay with the data where available.
Checkpoints belong in `checkpoints/` or `external/`, results in `results/`.

Public dataset names and loading APIs are unchanged. A loader `root=` override
still means the replacement `kd/dataset` root; supply the new `data/...` layout
under it. Old physical paths are not supported by alias directories or symlinks.
See [data and source requirements](../../docs/data.md).

Original-to-current paths and SHA256 values are recorded in
[the migration manifest](../../results/dataset_cleanup_20261027/layout.json).
The prior removal inventory is in
[the cleanup manifest](../../results/dataset_cleanup_20261027/manifest.json).
Historical audit manifests and frozen experiments retain their original paths.
Path and source fingerprints change; do not resume a frozen batch using this tree.
