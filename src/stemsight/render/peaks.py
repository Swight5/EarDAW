"""The outline of a track, for drawing it. Everything finer than a bucket is far below a pixel."""

from __future__ import annotations

import numpy as np

from stemsight.project import ProjectReader

BUCKET = 256  # samples
_AT_ONCE = 4096  # buckets


def peaks(project: ProjectReader, track: str | None, first: int = 0) -> np.ndarray:
    """(buckets, 2): the lowest and the highest sample of all channels in each bucket from `first` on. 32767 is full scale."""
    n = project.scene.meta.duration_samples
    buckets = -(-n // BUCKET)
    out = np.zeros((max(0, buckets - first), 2), "<i2")
    for a in range(first, buckets, _AT_ONCE):
        b = min(buckets, a + _AT_ONCE)
        x = project.part(track, a * BUCKET, b * BUCKET)
        x = np.pad(x, ((0, 0), (0, (b - a) * BUCKET - x.shape[1]))).reshape(x.shape[0], b - a, BUCKET)
        low, high = x.min((0, 2)), x.max((0, 2))
        out[a - first : b - first] = np.round(np.clip(np.stack([low, high], 1), -1, 1) * 32767)
    return out
