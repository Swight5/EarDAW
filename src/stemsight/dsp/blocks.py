"""Runs a filter over long audio in overlapping blocks, so memory stays flat."""

from __future__ import annotations

from collections.abc import Callable, Mapping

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
