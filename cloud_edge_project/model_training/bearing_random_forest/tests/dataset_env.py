from __future__ import annotations

import os
from pathlib import Path

import pytest


_DATASET_ROOT = os.environ.get("BEARING_DATASET_ROOT")
DATASET_ROOT = Path(_DATASET_ROOT) if _DATASET_ROOT else Path("__dataset_not_configured__")
REQUIRES_DATASET = pytest.mark.skipif(
    _DATASET_ROOT is None,
    reason="set BEARING_DATASET_ROOT to run tests that require the original MAT dataset",
)
