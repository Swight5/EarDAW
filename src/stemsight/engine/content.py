"""What a recording contains, second by second, so that music rules are not applied to a barking dog."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import median_filter

from stemsight.audit.coverage import runs
from stemsight.models import tagger

WINDOW, HOP = 2.0, 1.0
MUSIC = 0.1  # measured: songs score 0.7 and up, a lone tone 0.12, speech and effects under 0.07
SURE, LIKELY = 0.3, 0.12  # evidence needed to begin a stretch, and to let it carry on
BED_SEC = 4.0
Span = tuple[float, float]


@dataclass
class Bed:
    """One kind of sound that carries on for a while, such as rain."""

    start: float
    end: float
    tags: list[tuple[str, float]]


@dataclass
class Content:
    starts: np.ndarray  # seconds
    scores: np.ndarray  # (windows, labels)
    duration: float

    @cached_property
    def music(self) -> np.ndarray:
        return tagger.group(self.scores, "music")

    @cached_property
    def voice(self) -> np.ndarray:
        return tagger.group(self.scores, "voice")

    @cached_property
    def _effects(self) -> np.ndarray:
        """Scores with everything that is voice, music or too vague set to zero."""
        out = self.scores.copy()
        out[:, [*tagger.GROUPS["voice"], *tagger.GROUPS["music"], *tagger.VAGUE]] = 0
        return out

    @cached_property
    def _plain(self) -> np.ndarray:
        """Windows that clearly hold something other than music."""
        plain = _stretches(np.where(self.music < MUSIC, np.maximum(self.voice, self._effects.max(1)), 0))
        return median_filter(plain.astype(np.uint8), 5, mode="nearest").astype(bool) if len(plain) >= 5 else plain

    @property
    def has_music(self) -> bool:
        return bool(np.any(self.music >= MUSIC))

    def _span(self, a: int, b: int) -> Span:
        """Windows overlap by half, so each one speaks for its middle second."""
        start = 0.0 if a == 0 else float(self.starts[a]) + HOP / 2
        end = self.duration if b == len(self.starts) else float(self.starts[b]) + HOP / 2
        return start, end

    def plain_spans(self) -> list[Span]:
        """Stretches with no music in them."""
        return [self._span(a, b) for a, b in runs(self._plain)]

    def is_musical(self, t: float) -> bool:
        """False only where something else was clearly heard, so an unfamiliar tone may still be a note."""
        return not any(a <= t < b for a, b in self.plain_spans())

    def music_near(self, t: float, reach: float = 4.0) -> bool:
        """True where music was positively heard. Drum hits need this, because any thump looks like a drum."""
        near = np.abs(self.starts + WINDOW / 2 - t) <= reach + WINDOW / 2
        return bool(np.any(self.music[near] >= MUSIC))

    def beds(self) -> list[Bed]:
        out: list[Bed] = []
        for a, b in runs(_stretches(self._effects.max(1)), max_gap=1):
            start, end = self._span(a, b)
            if end - start >= min(BED_SEC, 0.9 * self.duration) and b - a >= 3:
                mean = self._effects[a:b].mean(0)
                top = [int(i) for i in np.argsort(-mean)[:3] if mean[i] >= 0.15]
                if top:
                    out.append(Bed(start, end, [(tagger.LABELS[i], round(float(mean[i]), 3)) for i in top]))
        return out


def _stretches(evidence: np.ndarray) -> np.ndarray:
    """True where evidence is likely, in stretches that are sure at least once."""
    out = np.zeros(len(evidence), bool)
    for a, b in runs(evidence >= LIKELY):
        out[a:b] = evidence[a:b].max() >= SURE
    return out


def listen(x: np.ndarray, sr: int) -> Content:
    """Tag mono audio in 2 s windows, one every second."""
    starts, scores = tagger.scores(x, sr, WINDOW, HOP)
    return Content(starts, scores, len(x) / sr)
