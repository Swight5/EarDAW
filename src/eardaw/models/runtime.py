"""Loads the small ONNX models that ship with EarDAW."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@contextlib.contextmanager
def _without_device_notes() -> Iterator[None]:
    """On virtual machines, onnxruntime warns about a virtual device while it is imported, before its log level can be set.

    Only that line is hidden. Everything else that is written to the error output meanwhile appears right after.
    """
    try:
        real = os.dup(2)
    except OSError:  # a program without an error output
        yield
        return
    with tempfile.TemporaryFile() as held:
        os.dup2(held.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(real, 2)
            os.close(real)
            held.seek(0)
            for line in held:
                if b"device_discovery.cc" not in line:
                    os.write(2, line)


with _without_device_notes():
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
    "panns_mobilenetv2.onnx": Bundled("panns_mobilenetv2", "mAP=0.383", "1bfff347d9af062c3c75f49c577e33abfbc1967c30cc929b2d3ac3526d7ced50", "CC-BY-4.0"),
    "silero_vad.onnx": Bundled("silero_vad", "2026-12-25", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31", "MIT"),
}


@lru_cache(maxsize=4)
def session(name: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS") or min(4, os.cpu_count() or 1))
    options.log_severity_level = 3
    return ort.InferenceSession(str(DATA / name), options, providers=["CPUExecutionProvider"])
