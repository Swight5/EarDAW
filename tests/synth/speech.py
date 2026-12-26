"""Real spoken words at exactly known times, made on this computer when the tests run. Nothing is committed."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr

from .audio import SR, place

GAP_MS = 500


def _engine() -> str:
    for name in ("say", "espeak-ng"):
        if shutil.which(name):
            return name
    pytest.skip("needs macOS `say` or espeak-ng to make test speech")


@lru_cache(maxsize=32)
def spoken_words(text: str) -> tuple[np.ndarray, ...]:
    """One clip per word, trimmed so that sample 0 is where the word becomes audible."""
    words = text.split()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x.wav"
        if _engine() == "say":
            spaced = f" [[slnc {GAP_MS}]] ".join(words)
            subprocess.run(["say", "-v", "Samantha", "--file-format=WAVE", "--data-format=LEF32@44100", "-o", str(out), spaced], check=True, timeout=60)
        else:
            spaced = f'<break time="{GAP_MS}ms"/>'.join(words)
            subprocess.run(["espeak-ng", "-m", "-v", "en-us", "-w", str(out), f"<speak>{spaced}</speak>"], check=True, timeout=60)
        x, sr = sf.read(out, dtype="float32", always_2d=True)
    y = soxr.resample(x.mean(1), sr, SR)
    y = y / np.max(np.abs(y))
    hop = SR // 200
    level = np.array([np.sqrt(np.mean(y[i : i + hop] ** 2)) for i in range(0, len(y) - hop, hop)])
    loud = np.flatnonzero(level > 0.02)
    pieces = np.split(loud, np.flatnonzero(np.diff(loud) > 0.25 * SR / hop) + 1)
    assert len(pieces) == len(words), f"expected {len(words)} words, heard {len(pieces)}"
    return tuple(y[p[0] * hop : (p[-1] + 4) * hop] for p in pieces)


def speech_at(text: str, times: list[float], sec: float, level: float = 0.5) -> np.ndarray:
    """Mono 44.1 kHz audio in which word i starts at `times[i]`."""
    out = np.zeros(int(sec * SR))
    for clip, t in zip(spoken_words(text), times, strict=True):
        place(out, level * clip, t)
    return out
