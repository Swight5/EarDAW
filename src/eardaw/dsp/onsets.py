"""Finds when sounds start, to the millisecond."""

from __future__ import annotations

from collections.abc import Iterator

import librosa
import numpy as np
import soxr
from scipy.ndimage import maximum_filter1d, median_filter

RATE = 22050
HOP = 110  # 5 ms
HOP_SEC = HOP / RATE


def resample(x: np.ndarray, sr: int, target: int = RATE) -> np.ndarray:
    """Mono in, mono float32 out."""
    y = np.asarray(x, np.float32)
    return y if sr == target else np.asarray(soxr.resample(y, sr, target))


def pieces(y: np.ndarray, n_fft: int, hop: int, size: int = 4096) -> Iterator[tuple[int, int, np.ndarray]]:
    """(first frame, end frame, audio) for `size` centred frames at a time, because a whole spectrogram is far larger than its audio.

    Transform each piece with `center=False` to get exactly the frames that one centred transform would give.
    """
    count = 1 + len(y) // hop
    for a in range(0, count, size):
        b = min(count, a + size)
        first, last = a * hop - n_fft // 2, (b - 1) * hop + n_fft // 2
        yield a, b, np.pad(y[max(0, first) : last], (max(0, -first), max(0, last - len(y))))


def flux(y: np.ndarray, fmin: float = 30.0, fmax: float = 11000.0, bands: int = 40) -> np.ndarray:
    """Onset strength of 22.05 kHz audio, one value every 5 ms. Zero for silence."""
    if len(y) < 1024 or not np.any(y):
        return np.zeros(1 + len(y) // HOP)
    mel = np.zeros((bands, 1 + len(y) // HOP), np.float32)
    for a, b, clip in pieces(y, 1024, HOP):
        mel[:, a:b] = librosa.feature.melspectrogram(
            y=clip, sr=RATE, n_fft=1024, win_length=512, hop_length=HOP, center=False, n_mels=bands, fmin=fmin, fmax=fmax, power=1.0
        )
    log = np.log1p(1000 * mel / mel.max())
    rise = np.maximum(log[:, 2:] - log[:, :-2], 0).mean(0)
    return np.concatenate([[0], rise, [0]])


def pick_peaks(env: np.ndarray, delta: float = 0.08, gap_sec: float = 0.05) -> np.ndarray:
    """Frames that are local maxima and stand clear of the local median."""
    if not len(env) or env.max() <= 0:
        return np.zeros(0, int)
    e = env / env.max()
    w = max(1, int(round(gap_sec / HOP_SEC)))
    floor = median_filter(e, size=int(0.4 / HOP_SEC) | 1)
    return np.flatnonzero((e == maximum_filter1d(e, 2 * w + 1)) & (e > floor + delta))


def attack_time(y: np.ndarray, sr: int, t: float, before: float = 0.04, after: float = 0.04, smooth_ms: int = 4) -> float | None:
    """Where the sound near time `t` really starts: the steepest rise in level, or None if nothing rises.

    For low notes, set `smooth_ms` to at least one period, or the wave's own swing looks like an attack.
    """
    hop = max(1, sr // 1000)
    a, b = int((t - before) * sr), int((t + after) * sr)
    k = max(4, smooth_ms)
    pad = 2 * k * hop
    seg = y[max(0, a - pad) : max(0, b + pad)].astype(np.float64)
    if len(seg) < (b - a) + pad // 2:
        return None
    lead = max(0, pad - a) if a < pad else 0  # samples missing before the start of the file
    seg = np.concatenate([np.zeros(lead), seg])
    origin = max(0, a - pad) - lead
    p = np.add.reduceat(seg**2, np.arange(0, len(seg), hop)) / hop
    level = np.log10(p + 1e-10 + 1e-4 * p.max())
    rise = np.array([level[i : i + k].mean() - level[max(0, i - k) : i].mean() if i else 0.0 for i in range(len(level) - k + 1)])
    lo, hi = (a - origin) // hop, (b - origin) // hop
    window = rise[lo : hi + 1]
    if not len(window) or window.max() < 0.15:  # 1.5 dB
        return None
    i = lo + int(np.argmax(window))
    base = level[max(0, i - k) : i].mean() if i else level.min()
    top = level[i : i + k].max()
    j = i
    while j > lo and level[j - 1] > base + 0.2 * (top - base):
        j -= 1
    while j < hi and level[j] <= base + 0.2 * (top - base):
        j += 1
    return max(0.0, (origin + j * hop) / sr)
