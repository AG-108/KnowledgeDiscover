"""Make the checkout importable when running an example as a script."""

import sys
from pathlib import Path


def bootstrap_project_root():
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    return root
