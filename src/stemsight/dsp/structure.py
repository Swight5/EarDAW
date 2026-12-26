"""Splits a recording into sections and says which ones repeat. Names such as "chorus" are low-confidence guesses."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .onsets import RATE, resample
from .rhythm import BeatGrid

BLOCK_SEC = 2.0  # stands in for a bar when there is no beat grid
CONTEXT = 4  # bars compared on each side of a possible boundary
SHORTEST = 2  # bars
NEW_SECTION = 0.45
SAME_GROUP = 0.4
SILENCE_DB = -60.0


@dataclass
class SectionSpan:
    start: float  # seconds
    end: float
    group: str  # sections that sound alike share a letter
    label: str
    confidence: float
    bar_start: int | None = None
    bar_end: int | None = None


def _edges(duration: float, grid: BeatGrid | None) -> np.ndarray:
    if grid is None:
        inner = np.arange(BLOCK_SEC, duration - 0.5 * BLOCK_SEC, BLOCK_SEC)
    else:
        inner = grid.beats[(grid.beat_numbers == 1) & (grid.beats > 0.3) & (grid.beats < duration - 0.3)]
    return np.concatenate([[0.0], inner, [duration]])


def _bar_features(y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per bar: band levels in dB, unit pitch-class profile, and overall level in dBFS."""
    hop = 1024
    spec = np.abs(librosa.stft(y, n_fft=4096, hop_length=hop)) ** 2
    mel = librosa.filters.mel(sr=RATE, n_fft=4096, n_mels=24, fmin=30, fmax=10000) @ spec
    chroma = librosa.feature.chroma_stft(S=spec, sr=RATE, n_fft=4096, tuning=0.0, norm=None)
    frames = np.clip((edges * RATE / hop).round().astype(int), 0, spec.shape[1])
    pick = [slice(a, max(a + 1, b)) if a < spec.shape[1] else slice(spec.shape[1] - 1, None) for a, b in zip(frames[:-1], frames[1:], strict=True)]
    bands = np.array([mel[:, s].mean(1) for s in pick])
    bands = 10 * np.log10(bands + 1e-6 * bands.max() + 1e-12)
    pitches = np.array([chroma[:, s].mean(1) for s in pick])
    samples = (edges * RATE).astype(int)
    level = np.array([10 * np.log10(np.mean(y[a:b].astype(np.float64) ** 2) + 1e-12) if b > a else -120.0 for a, b in zip(samples[:-1], samples[1:], strict=True)])
    return bands, pitches, level


def _distance(bands: np.ndarray, pitches: np.ndarray, a: slice, b: slice) -> float:
    """Difference in tone and harmony between two stretches of bars; about 0 for a repeat, above 1 for a new part."""
    tone = float(np.sqrt(np.mean((bands[a].mean(0) - bands[b].mean(0)) ** 2))) / 10
    p, q = pitches[a].sum(0), pitches[b].sum(0)
    size = np.linalg.norm(p) * np.linalg.norm(q)
    return tone + (1 - float(p @ q / size) if size > 1e-12 else 0.0)


def _mean_db(level: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(10 ** (level / 10))))


def find_sections(x: np.ndarray, sr: int, grid: BeatGrid | None) -> list[SectionSpan]:
    duration = len(x) / sr
    if duration <= 0:
        return []
    y = resample(x, sr)
    y = np.pad(y, (0, max(0, 4096 - len(y))))
    edges = _edges(duration, grid)
    n = len(edges) - 1
    cuts = [0, n]
    novelty = np.zeros(n + 1)
    bands, pitches, level = _bar_features(y, edges)
    # Split at the strongest change, then look again inside each half. Comparing only within a half keeps
    # the bars beside a boundary from looking new themselves.
    todo = [(0, n)]
    while todo:
        a, b = todo.pop()
        change = {i: _distance(bands, pitches, slice(max(a, i - CONTEXT), i), slice(i, min(b, i + CONTEXT))) for i in range(a + SHORTEST, b - SHORTEST + 1)}
        i = max(change, key=lambda k: change[k], default=0)
        if i and change[i] >= NEW_SECTION:
            novelty[i] = change[i]
            cuts.append(i)
            todo += [(a, i), (i, b)]
    cuts.sort()
    quiet = [_mean_db(level[a:b]) < SILENCE_DB for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    cuts = [c for i, c in enumerate(cuts) if not (0 < i < len(quiet) and quiet[i - 1] and quiet[i])]
    spans = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]

    groups: list[tuple[str, slice]] = []
    out = []
    for s in spans:
        name = next((g for g, first in groups if _distance(bands, pitches, first, s) < SAME_GROUP), None) if len(spans) > 1 else "A"
        if name is None:
            name = chr(ord("A") + min(25, len(groups)))
            groups.append((name, s))
        sure = float(np.clip(novelty[s.start] if s.start else 1.0, 0, 1))
        first_bar = last_bar = None
        if grid is not None:
            first_bar = grid.bar_of(int(edges[s.start] * sr))
            last_bar = max(first_bar, grid.bar_of(int((edges[s.stop] - 0.05) * sr)))
        out.append(SectionSpan(float(edges[s.start]), float(edges[s.stop]), name, "unknown", round(sure, 3), first_bar, last_bar))
    _guess_names(out, [_mean_db(level[s]) for s in spans], [float(bands[s, :5].mean()) for s in spans])
    return out


def _guess_names(sections: list[SectionSpan], level: list[float], bass: list[float]) -> None:
    def name(i: int, label: str, confidence: float) -> None:
        sections[i].label, sections[i].confidence = label, min(sections[i].confidence, confidence)

    for i, v in enumerate(level):
        if v < SILENCE_DB:
            sections[i].label = "silence"
    live = [i for i, s in enumerate(sections) if s.label != "silence"]
    if len(live) < 3:
        return
    count = {g: sum(sections[i].group == g for i in live) for g in {sections[i].group for i in live}}
    loud = {g: np.mean([level[i] for i in live if sections[i].group == g]) for g in count}
    repeated = sorted((g for g in count if count[g] >= 2), key=lambda g: -loud[g])
    if len(repeated) >= 2 and loud[repeated[0]] > loud[repeated[1]] + 1.5:
        for i in live:
            if sections[i].group == repeated[0]:
                name(i, "chorus", 0.35)
            elif sections[i].group == repeated[1]:
                name(i, "verse", 0.3)
    middle = float(np.median([level[i] for i in live]))
    for i, label in ((live[0], "intro"), (live[-1], "outro")):
        if count[sections[i].group] == 1 and level[i] < middle - 3:
            name(i, label, 0.4)
    for a, i, b in zip(live[:-2], live[1:-1], live[2:], strict=True):
        if count[sections[i].group] == 1 and bass[i] < min(bass[a], bass[b]) - 10:
            name(i, "breakdown", 0.4)
            if level[b] > level[i] + 6:
                name(b, "drop", 0.35)
