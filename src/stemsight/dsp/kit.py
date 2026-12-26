"""Tells the drum kit apart from foreign sounds that a separator put into the drum stem.

A kit repeats itself: most hits have near twins elsewhere in the song. A door slam does not. Being unlike
everything else is not enough, though, because a crash or a tom fill can also happen just once. So whatever a hit
adds beyond its twins must also hold its level, where a struck object fades, or be broad and off the beat grid.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import nnls

from .blocks import band_power
from .drums import HOP, HOP_SEC, LEAD, RATE, DrumHit, _prepare

# Limits sit in gaps measured on about 1100 real onsets and on foreign sounds mixed into synthetic songs.
UNLIKE = 0.35  # share of a hit no mixture of other hits explains; 95% of real hits stay under 0.2
UNLIKE_OWN = 0.2  # the same within one drum's own bands
STRONG_DB = -6.0  # against the median hit; weaker oddities are ghost notes and leaks
BROAD = 2.3  # breadth of the unexplained part against a pure tone's; leaked notes and ringing toms reach 1.9, foreign sounds 2.7
OFF_GRID_SEC = 0.025
HOLDS = 0.85  # level kept after 100 ms; a crash cymbal is below 0.75 by then
HELD_DB = -9.0  # strength of the unexplained part that holds; no real onset came close
AWAY_SEC = 1.5  # twins must come from elsewhere, or the clicks of a crackle would explain each other
CLUSTER_SEC = 0.25
FEWEST = 8  # other hits needed to know what the kit sounds like
MOST = 200  # other hits compared with, spread over the song
EDGES_HZ = np.geomspace(40, 16000, 25)
CENTRES_HZ = np.sqrt(EDGES_HZ[:-1] * EDGES_HZ[1:])
OWN_HZ = {"kick": (35, 350), "tom": (35, 350), "snare": (350, 6000), "hihat": (7000, 16000), "cymbal": (7000, 16000), "other": (0, 20000)}


@dataclass
class Foreign:
    hits: set[int] = field(default_factory=set)  # drum hits that are not the kit's
    times: list[float] = field(default_factory=list)  # when foreign sounds strike, even together with a real drum


def _spectrum(x: np.ndarray, sr: int) -> np.ndarray:
    return band_power(_prepare(x, sr), 2048, HOP, np.round(EDGES_HZ * 2048 / RATE).astype(int))


@lru_cache(maxsize=1)
def _tone_breadth() -> np.ndarray:
    """How many bands a pure tone at each band's centre covers, because the window smears low tones over several."""
    n, edges = 2048, np.round(EDGES_HZ * 2048 / RATE).astype(int)
    tones = np.sin(2 * np.pi * np.outer(CENTRES_HZ, np.arange(n)) / RATE) * np.hanning(n)
    return _breadth(np.add.reduceat(np.abs(np.fft.rfft(tones)) ** 2, edges, axis=1)[:, :-1])


def _breadth(power: np.ndarray) -> np.ndarray:
    """Effective number of bands: 1 when one band holds everything, n when n bands share it equally."""
    return power.sum(-1) ** 2 / (np.sum(power**2, axis=-1) + 1e-30)


def _is_broad(power: np.ndarray) -> bool:
    centre = np.exp(np.sum(power * np.log(CENTRES_HZ)) / (power.sum() + 1e-30))
    return bool(_breadth(power) >= BROAD * np.interp(centre, CENTRES_HZ, _tone_breadth()))


def _onsets(hits: Sequence[DrumHit]) -> list[list[int]]:
    """Indices of hits that strike together."""
    out: list[list[int]] = []
    for i in sorted(range(len(hits)), key=lambda i: hits[i].time):
        if out and hits[i].time - hits[out[-1][0]].time < 0.02:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _before(p: np.ndarray, frame: int) -> np.ndarray:
    return np.median(p[:, max(0, frame - 12) : max(1, frame - 4)], axis=1)


def _added(p: np.ndarray, frame: int, following: int) -> np.ndarray:
    """Amplitude per band that a hit adds to what was there before, measured before the next hit."""
    end = max(frame + 4, min(frame + 12, following - 3))
    part = p[:, frame:end]
    return np.sqrt(np.maximum(part.mean(1) - _before(p, frame), 0)) if part.shape[1] else np.zeros(len(p))


def _holding(p: np.ndarray, frame: int, following: int) -> np.ndarray:
    """Bands whose added level has not faded shortly before the next hit. None when that comes within 180 ms."""
    end = min(following, frame + 64, p.shape[1])
    if end - frame < 36:
        return np.zeros(len(p), bool)
    base = _before(p, frame)
    early = np.convolve(p[:, frame + 4 : frame + 13].mean(1) - base, [1, 1, 1], "same")
    late = np.convolve(p[:, end - 12 : end - 3].mean(1) - base, [1, 1, 1], "same")
    return (early > 0) & (late > HOLDS * early)


def find_foreign(
    x: np.ndarray, sr: int, hits: Sequence[DrumHit], off_grid: Callable[[float], float] | None = None, mix: np.ndarray | None = None
) -> Foreign:
    """What in `hits`, found in the mono drum stem `x`, is not the kit's.

    `off_grid` returns the seconds from a time to the nearest place where music would put a hit; leave it out when
    there is no steady beat. `mix` helps to judge whether a sound holds its level when only part of it is in the stem.
    """
    onsets = _onsets(hits)
    found = Foreign()
    if len(onsets) <= FEWEST:
        return found
    times = np.array([hits[g[0]].time for g in onsets])
    on_beat = [off_grid is None or off_grid(float(t)) <= OFF_GRID_SEC for t in times]
    p = _spectrum(x, sr)
    whole = p if mix is None else _spectrum(mix, sr)
    frames = [int((t + LEAD / RATE) / HOP_SEC) for t in times] + [p.shape[1]]
    added = np.array([_added(p, frames[i], frames[i + 1]) for i in range(len(onsets))])
    size = np.linalg.norm(added, axis=1)
    usual = float(np.median(size))

    odd: dict[int, np.ndarray] = {}  # how far each unusual hit is from the best mixture of its twins
    foreign = set()
    for i, t in enumerate(times):
        others = np.flatnonzero((np.abs(times - t) > AWAY_SEC) & (size > 0))
        if len(others) < FEWEST or size[i] <= 0:
            continue
        others = others[np.unique(np.linspace(0, len(others) - 1, min(len(others), MOST)).astype(int))]
        weights, misfit = nnls(added[others].T, added[i])
        difference = added[i] - added[others].T @ weights
        extra = np.maximum(difference, 0) ** 2
        held = float(extra[_holding(whole, frames[i], frames[i + 1])].sum())
        if misfit >= UNLIKE * size[i]:
            odd[i] = np.abs(difference)
            if not on_beat[i] and _is_broad(extra) and size[i] > usual * 10 ** (STRONG_DB / 20):
                foreign.add(i)
        if held > usual**2 * 10 ** (HELD_DB / 10):
            odd[i] = np.abs(difference)
            foreign.add(i)

    for step in (1, -1):  # a crackle is many clicks: once one is foreign, its odd neighbours are too
        for i in range(len(onsets))[::step]:
            if i in odd and i - step in foreign and abs(times[i] - times[i - step]) <= CLUSTER_SEC:
                foreign.add(i)

    for i in sorted(foreign):
        found.times.append(float(times[i]))
        for h in onsets[i]:
            lo, hi = OWN_HZ[hits[h].drum]
            own = (CENTRES_HZ >= lo) & (CENTRES_HZ < hi)
            is_itself = np.linalg.norm(odd[i][own]) < UNLIKE_OWN * np.linalg.norm(added[i][own])
            if not (on_beat[i] and is_itself):
                found.hits.add(h)
    return found
