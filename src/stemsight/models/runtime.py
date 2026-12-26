"""Loads the small ONNX models that ship with StemSight."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort

DATA = Path(__file__).parent / "data"


@lru_cache(maxsize=4)
def session(name: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS") or min(4, os.cpu_count() or 1))
    options.log_severity_level = 3
    return ort.InferenceSession(str(DATA / name), options, providers=["CPUExecutionProvider"])
