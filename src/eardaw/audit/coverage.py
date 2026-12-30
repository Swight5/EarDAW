"""Finds energy that no event explains. Regions are (start_sample, end_sample, level_dbfs)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from scipy.ndimage import uniform_filter1d

FLOOR_DBFS = -60.0
RELATIVE_DB = 30.0
MIN_SEC = 0.05
HOP_SEC = 0.01
TAIL_SEC = 6.0  # the longest fade-out credited to an event
SMEAR_SEC, SMEAR = 0.1, 10**-1.2  # separators spread an onset up to 100 ms ahead of itself, over 12 dB down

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


def ring_out(x: np.ndarray, spans: Iterable[tuple[int, int]], sr: int) -> list[tuple[int, int]]:
    """The spans merged, each extended to where its sound really begins and ends.

    A fading tail belongs to the event before it, until the level rises again or stops falling by at least 1 dB
    per 200 ms. Faint sound in the last 100 ms before a much louder onset is that onset, smeared by the separator.
    """
    hop, n = max(1, int(sr * HOP_SEC)), x.shape[1]
    merged: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    power = frame_power(x, hop)
    level = uniform_filter1d(power, 5, mode="nearest") if n else power
    out: list[tuple[int, int]] = []
    for i, (a, b) in enumerate(merged):
        last = merged[i + 1][0] if i + 1 < len(merged) else n
        tail = level[b // hop : min(b // hop + int(TAIL_SEC / HOP_SEC), last // hop + 1)]
        if len(tail) > 2:
            rises = np.flatnonzero(tail > 1.5 * np.minimum.accumulate(tail) + 1e-9)
            end = int(rises[0]) if len(rises) else len(tail)
            steady = np.flatnonzero(tail[20:end] > 0.8 * tail[: max(0, end - 20)])
            if len(steady):
                end = int(steady[0])
            if end > 1 and tail[end - 1] < 0.8 * tail[0]:
                b = min(last, b + end * hop)
        first = a // hop
        lead = power[max(out[-1][1] // hop if out else 0, first - int(SMEAR_SEC / HOP_SEC)) : first]
        if len(lead):
            loud = np.flatnonzero(lead[:-1] > SMEAR * power[first : first + 10].max(initial=0))
            quiet = int(loud[-1]) + 1 if len(loud) else 0
            audible = np.flatnonzero(lead[quiet:] > 1e-7)
            a = min(a, (first - len(lead) + quiet + int(audible[0])) * hop) if len(audible) else a
        out.append((max(0, a), b))
    return out
