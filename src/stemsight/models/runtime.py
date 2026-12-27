"""Loads the small ONNX models that ship with StemSight."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True, slots=True)
class Bundled:
    id: str
    version: str
    sha256: str
    license: str


BUNDLED = {
    "nmp.onnx": Bundled("basic_pitch", "icassp_2022", "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec", "Apache-2.0"),
    "panns_mobilenetv2.onnx": Bundled("panns_mobilenetv2", "mAP=0.383", "92e9a69d8e9d7fdc79f92468e45c2f0cb3a72a50b4efb39778cdbe59fe4db67e", "CC-BY-4.0"),
    "silero_vad.onnx": Bundled("silero_vad", "2026-12-25", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31", "MIT"),
}


@lru_cache(maxsize=4)
def session(name: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS") or min(4, os.cpu_count() or 1))
    options.log_severity_level = 3
    return ort.InferenceSession(str(DATA / name), options, providers=["CPUExecutionProvider"])
