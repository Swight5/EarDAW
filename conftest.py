"""Test-wide settings. Must run before NumPy or PyTorch load."""

import os

# Tests never download models: anything that is not already in the cache is skipped.
os.environ.setdefault("STEMSIGHT_OFFLINE", "1")

# Keep parallel workers from each claiming every CPU core.
if "PYTEST_XDIST_WORKER" in os.environ:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "2")
