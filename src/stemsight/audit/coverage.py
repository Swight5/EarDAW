"""Finds energy that no event explains. Regions are (start_sample, end_sample, level_dbfs)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

FLOOR_DBFS = -60.0
RELATIVE_DB = 30.0
MIN_SEC = 0.05
HOP_SEC = 0.01

Region = tuple[int, int, float]


def frame_power(x: np.ndarray, hop: int) -> np.ndarray:
    """Mean-square per non-overlapping hop, averaged over channels. The last partial hop is kept."""
    p = np.mean(x.astype(np.float64) ** 2, axis=0)
    edges = np.arange(0, len(p), hop)
    return np.add.reduceat(p, edges) / np.diff(np.append(edges, len(p))) if len(p) else np.zeros(0)


def _db(p: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(p, 1e-20))


def runs(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Half-open index ranges where mask is true, merging gaps of up to `max_gap`."""
    d = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    out: list[tuple[int, int]] = []
    for s, e in zip(d[::2], d[1::2], strict=True):
        if out and s - out[-1][1] <= max_gap:
            out[-1] = (out[-1][0], int(e))
        else:
            out.append((int(s), int(e)))
    return out


def _regions(mask: np.ndarray, power: np.ndarray, hop: int, n: int, sr: int) -> list[Region]:
    out = []
    for s, e in runs(mask, max_gap=int(MIN_SEC / HOP_SEC)):
        if (e - s) * hop >= MIN_SEC * sr:
            out.append((s * hop, min(e * hop, n), float(_db(np.asarray(np.mean(power[s:e]))))))
    return out


def significant_regions(x: np.ndarray, mix: np.ndarray, sr: int) -> list[Region]:
    """At least 50 ms, above -60 dBFS and within 30 dB of the mix at that moment."""
    hop = max(1, int(sr * HOP_SEC))
    p, m = frame_power(x, hop), frame_power(mix, hop)
    return _regions((_db(p) > FLOOR_DBFS) & (_db(p) > _db(m) - RELATIVE_DB), p, hop, x.shape[1], sr)


def _covered(n: int, spans: Iterable[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(n, bool)
    for s, e in spans:
        mask[max(0, s) : max(0, e)] = True
    return mask


def event_coverage_pct(stem: np.ndarray, spans: Sequence[tuple[int, int]], sr: int) -> float | None:
    p = np.sum(stem.astype(np.float64) ** 2, axis=0)
    total = float(p.sum())
    return min(100.0, 100 * float(p[_covered(len(p), spans)].sum()) / total) if total else None


def uncovered_regions(stem: np.ndarray, spans: Sequence[tuple[int, int]], sr: int, mix: np.ndarray | None = None) -> list[Region]:
    """Significant parts of a stem that lie outside every event."""
    left = np.where(_covered(stem.shape[1], spans), 0, stem)
    return significant_regions(left, stem if mix is None else mix, sr)
