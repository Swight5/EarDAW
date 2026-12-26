"""Real spoken words at exactly known times, made on this computer when the tests run. Nothing is committed."""

from __future__ import annotations

import hashlib
import os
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


CACHE = Path(__file__).parents[2] / ".pytest_cache" / "speech"


@lru_cache(maxsize=32)
def spoken_words(text: str) -> tuple[np.ndarray, ...]:
    """One clip per word, trimmed so that sample 0 is where the word becomes audible. Kept between test runs."""
    saved = CACHE / f"{_engine()}-{hashlib.sha256(text.encode()).hexdigest()[:16]}.npz"
    if saved.exists():
        with np.load(saved) as z:
            return tuple(z[k] for k in sorted(z.files))
    clips = _speak(text.split())
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".npz", delete=False) as f:
        np.savez(f, **{f"w{i:03d}": c for i, c in enumerate(clips)})
    os.replace(f.name, saved)
    return clips


def _speak(words: list[str]) -> tuple[np.ndarray, ...]:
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


def sung_phrase() -> np.ndarray:
    """A macOS novelty voice singing real words to a tune (44.1 kHz mono). Skips where it is not installed."""
    saved = CACHE / "good-news.npy"
    if not saved.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.wav"
            cmd = ["say", "-v", "Good News", "--file-format=WAVE", "--data-format=LEF32@44100", "-o", str(out), "we are singing in the rain together tonight"]
            if not shutil.which("say") or subprocess.run(cmd, capture_output=True, timeout=60).returncode or not out.exists():
                pytest.skip("needs the macOS singing voice")
            np.save(saved, sf.read(out, dtype="float32")[0])
    return np.load(saved)
