"""Levels: LUFS (ITU-R BS.1770-4), loudness range (EBU Tech 3342), true peak, RMS, crest, noise floor.

Input is (channels, frames). Anything that cannot be measured is None, never a made-up number.
"""

from __future__ import annotations

import warnings

import numpy as np
import soxr

from stemsight.audit.coverage import frame_power


def db(power: float) -> float:
    return float(10 * np.log10(power))


def _channels(x: np.ndarray) -> np.ndarray:
    """(frames, channels). BS.1770 defines weights for up to five channels, so more are folded to mono."""
    return x.T.astype(np.float64) if x.shape[0] <= 5 else x.astype(np.float64).mean(0)[:, None]


def integrated_lufs(x: np.ndarray, sr: int) -> float | None:
    import pyloudnorm

    if x.shape[1] < 0.4 * sr or not np.any(x):
        return None
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        v = float(pyloudnorm.Meter(sr).integrated_loudness(_channels(x)))
    return v if np.isfinite(v) else None


def loudness_range(x: np.ndarray, sr: int) -> float | None:
    """Needs at least a few 3-second windows to mean anything."""
    import pyloudnorm

    if x.shape[1] < 5 * sr or not np.any(x):
        return None
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        try:
            v = float(pyloudnorm.Meter(sr).loudness_range(_channels(x)))
        except (ValueError, IndexError):  # everything was gated out
            return None
    return v if np.isfinite(v) else None


def true_peak_dbtp(x: np.ndarray, sr: int, chunk_sec: float = 10.0) -> float | None:
    """Peak of the 4x oversampled wave, in chunks that overlap so no edge is missed."""
    if not x.size or not np.any(x):
        return None
    peak = float(np.max(np.abs(x)))
    n, edge = int(chunk_sec * sr), 256
    for s in range(0, x.shape[1], n):
        c = x[:, max(0, s - edge) : s + n + edge]
        if np.max(np.abs(c)) * 1.5 > peak:  # quieter chunks cannot raise the result
            padded = np.pad(c, ((0, 0), (edge, edge))).astype(np.float32)
            peak = max(peak, float(np.max(np.abs(soxr.resample(padded.T, sr, 4 * sr, quality="HQ")))))
    return 2 * db(peak)


def rms_dbfs(x: np.ndarray) -> float | None:
    p = float(np.mean(x.astype(np.float64) ** 2)) if x.size else 0.0
    return db(p) if p > 0 else None


def crest_db(x: np.ndarray) -> float | None:
    p = float(np.mean(x.astype(np.float64) ** 2)) if x.size else 0.0
    return db(float(np.max(np.abs(x))) ** 2 / p) if p > 0 else None


def noise_floor_dbfs(x: np.ndarray, sr: int) -> float | None:
    """10th percentile of 50 ms frame levels, ignoring digital silence."""
    p = frame_power(x, max(1, sr // 20))
    p = p[p > 1e-20]
    return db(float(np.percentile(p, 10))) if len(p) else None
