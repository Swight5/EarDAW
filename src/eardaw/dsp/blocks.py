"""Runs a filter over long audio in overlapping blocks, so memory stays flat."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import librosa
import numpy as np

Filter = Callable[[np.ndarray, int], Mapping[str, np.ndarray]]


def process_blocks(x: np.ndarray, fn: Filter, block: int, overlap: int) -> dict[str, np.ndarray]:
    """`fn(chunk, start)` returns arrays shaped like `chunk`. Crossfades sum to exactly one."""
    n = x.shape[-1]
    if n <= block + overlap:
        return {k: np.asarray(v, np.float32) for k, v in fn(x, 0).items()}
    out: dict[str, np.ndarray] = {}
    ramp = np.linspace(0, 1, overlap, dtype=np.float32)
    for start in range(0, n, block):
        end = min(n, start + block + overlap)
        if start and end - start <= overlap:
            break
        w = np.ones(end - start, np.float32)
        if start:
            w[:overlap] = ramp
        if end < n and n - (start + block) > overlap:
            w[-overlap:] = 1 - ramp
        for k, v in fn(x[..., start:end], start).items():
            out.setdefault(k, np.zeros(x.shape, np.float32))[..., start:end] += v * w
    return out


def band_power(y: np.ndarray, n_fft: int, hop: int, edges: Sequence[int] | np.ndarray, block: int = 8192) -> np.ndarray:
    """(bands, frames) power between neighbouring FFT bins in `edges`, `block` frames at a time.

    Frames are centred, so frame `i` describes the sound around sample `i * hop`.
    """
    bins = np.asarray(edges, int)
    total = 1 + len(y) // hop
    out = np.zeros((len(bins) - 1, total), np.float32)
    padded = np.pad(np.asarray(y, np.float32), (n_fft // 2, n_fft))
    for a in range(0, total, block):
        b = min(total, a + block)
        spec = np.abs(librosa.stft(padded[a * hop : (b - 1) * hop + n_fft], n_fft=n_fft, hop_length=hop, center=False)) ** 2
        out[:, a:b] = np.add.reduceat(spec, bins[:-1], axis=0)[:, : b - a] if bins[-1] >= len(spec) else np.add.reduceat(spec, bins, axis=0)[:-1, : b - a]
    return out
