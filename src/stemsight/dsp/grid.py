"""Where the bars and beats of a recording are. Kept free of heavy imports, because every reader of a project needs it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from stemsight.schema import Beat, Position, Scene, TimeSignature


@dataclass
class BeatGrid:
    """Every beat inside the file, numbered by bar."""

    beats: np.ndarray  # seconds
    bar_numbers: np.ndarray
    beat_numbers: np.ndarray
    local_bpm: np.ndarray
    confidence: np.ndarray
    bpm: float
    bpm_confidence: float
    numerator: int
    meter_confidence: float
    sample_rate: int
    _edges: tuple[np.ndarray, np.ndarray, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        first, last = 60 / self.local_bpm[0], 60 / self.local_bpm[-1]
        t = np.concatenate([[self.beats[0] - first], self.beats, [self.beats[-1] + last, self.beats[-1] + 2 * last]])
        beat, bar = list(self.beat_numbers), list(self.bar_numbers)
        for _ in range(2):
            wrap = beat[-1] >= self.numerator
            beat.append(1 if wrap else beat[-1] + 1)
            bar.append(bar[-1] + wrap)
        starts_bar = beat[0] == 1
        beat.insert(0, self.numerator if starts_bar else beat[0] - 1)
        bar.insert(0, max(0, bar[0] - starts_bar))
        self._edges = (t, np.array(bar), np.array(beat))

    def position(self, sample: int) -> Position:
        t, bars, numbers = self._edges
        sec = sample / self.sample_rate
        i = int(np.clip(np.searchsorted(t, sec, "right") - 1, 0, len(t) - 2))
        width = t[i + 1] - t[i]
        q = round((sec - t[i]) / width * 4) / 4
        grid_time = t[i] + q * width
        if q >= 1:
            i, q = i + 1, q - 1
        return Position(bar=int(bars[i]), beat=float(numbers[i] + q), grid_offset_ms=round((sec - grid_time) * 1000, 3))

    def tempo_at(self, sec: float) -> float:
        """Beats per minute at the beat that `sec` lies in."""
        return float(self.local_bpm[int(np.clip(np.searchsorted(self.beats, sec, "right") - 1, 0, len(self.beats) - 1))])

    def off_grid(self, sec: float) -> float:
        """Seconds to the nearest quarter or third of a beat, which covers straight, swung and triplet playing."""
        t, _, _ = self._edges
        i = int(np.clip(np.searchsorted(t, sec, "right") - 1, 0, len(t) - 2))
        width = t[i + 1] - t[i]
        phase = (sec - t[i]) / width
        return float(min(abs(phase - round(phase * k) / k) for k in (4, 3)) * width)

    def bar_of(self, sample: int) -> int:
        t, bars, _ = self._edges
        return int(bars[int(np.clip(np.searchsorted(t, sample / self.sample_rate + 1e-4, "right") - 1, 0, len(t) - 1))])

    def bar_span(self, first: int, last: int) -> tuple[float, float] | None:
        """Seconds from the start of bar `first` to the end of bar `last`."""
        t, bars, _ = self._edges
        inside = np.flatnonzero((bars >= first) & (bars <= last))
        if not len(inside):
            return None
        end = t[inside[-1] + 1] if inside[-1] + 1 < len(t) else t[-1]
        return max(0.0, float(t[inside[0]])), float(end)

    @property
    def time_signature(self) -> TimeSignature:
        return TimeSignature(numerator=self.numerator, denominator=4, confidence=self.meter_confidence)

    def to_schema(self) -> list[Beat]:
        rows = zip(self.beats, self.bar_numbers, self.beat_numbers, self.local_bpm, self.confidence, strict=True)
        return [
            Beat(sample=int(round(t * self.sample_rate)), bar=int(b), beat=int(n), local_bpm=round(float(v), 3), confidence=round(float(c), 3))
            for t, b, n, v, c in rows
        ]


def grid_of(scene: Scene) -> BeatGrid | None:
    """The beat grid of a saved scene, or None when it has no beats."""
    rows, meta = scene.beat_grid, scene.meta
    if not rows or meta.bpm is None or meta.time_signature is None:
        return None
    return BeatGrid(
        beats=np.array([b.sample for b in rows]) / meta.sample_rate,
        bar_numbers=np.array([b.bar for b in rows]),
        beat_numbers=np.array([b.beat for b in rows]),
        local_bpm=np.array([b.local_bpm for b in rows]),
        confidence=np.array([b.confidence for b in rows]),
        bpm=meta.bpm,
        bpm_confidence=meta.bpm_confidence,
        numerator=meta.time_signature.numerator,
        meter_confidence=meta.time_signature.confidence,
        sample_rate=meta.sample_rate,
    )
