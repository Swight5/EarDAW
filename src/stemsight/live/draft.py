"""Pass A: quick guesses from the last two seconds, twice a second. Pass B replaces them a few seconds later."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from stemsight.dsp.drums import classify_drums
from stemsight.dsp.harmony import find_chords
from stemsight.dsp.rhythm import track_beats_dsp
from stemsight.engine.content import LIKELY, SURE
from stemsight.engine.events import Clock, chord_event, drum_event, sfx_event
from stemsight.models import tagger
from stemsight.plugins.registry import Registry
from stemsight.schema import ChordEvent, SfxEvent, Tag, event_id

from .reconcile import NEAR_SEC, Placed

LOOK_SEC, STEP_SEC = 2.0, 0.5
TEMPO_SEC = 8.0
SETTLED_SEC = 0.15  # a hit needs this much sound after it before its drum can be told
STEADY = 0.35
MUSIC = 0.2  # for one window by itself. Measured: songs score 0.25 and up from the first half second, a lone thump up to 0.17
DRAFT = {"status": "draft", "source_pass": "A"}


class Drafter:
    def __init__(self, sr: int, registry: Registry | None = None):
        self.sr = sr
        self.music = 0.0  # how sure the tagger is that music is playing right now
        self._until = 0.0
        self._last: deque[tuple[str, float]] = deque(maxlen=32)
        self._chord: ChordEvent | None = None
        self._sound: SfxEvent | None = None
        self._effects = np.ones(len(tagger.LABELS), bool)
        self._effects[[*tagger.GROUPS["voice"], *tagger.GROUPS["music"], *tagger.VAGUE]] = False

    def step(self, read: Callable[[int, int], np.ndarray], now: int) -> tuple[list[Placed], tuple[float, float] | None]:
        """New and changed drafts for everything up to sample `now`, and a tempo with its confidence if there is one.

        `read(first, last)` gives (channels, frames) audio.
        """
        first = max(0, now - round(LOOK_SEC * self.sr))
        x = read(first, now).mean(0)
        if len(x) < 0.4 * self.sr or float(np.max(np.abs(x))) < 1e-3:
            self._chord = self._sound = None
            self.music = 0.0
            self._until = now / self.sr
            return [], None
        _, p = tagger.scores(x, self.sr, LOOK_SEC, LOOK_SEC)
        scores = p.max(0)
        self.music = float(tagger.group(scores[None], "music")[0])
        out: list[Placed] = []
        bpm = None
        at = first / self.sr
        if self.music >= MUSIC:
            out += self._drums(x, at, now)
            out += self._chords(x, at, now)
            long = read(max(0, now - round(TEMPO_SEC * self.sr)), now).mean(0)
            if len(long) >= 4 * self.sr and (track := track_beats_dsp(long, self.sr)) and track.confidence >= STEADY and len(track.beats) >= 4:
                bpm = (float(60 / np.median(np.diff(track.beats))), track.confidence / 2)
        else:
            self._chord = None
            self._until = now / self.sr - SETTLED_SEC
        out += self._sounds(scores, x, first, now)
        return out, bpm

    def _drums(self, x: np.ndarray, at: float, now: int) -> list[Placed]:
        until = now / self.sr - SETTLED_SEC
        clock = Clock(self.sr, now, None)
        out: list[Placed] = []
        for h in classify_drums(x, self.sr, x):
            t = at + h.time
            if h.drum == "other" or not self._until - NEAR_SEC <= t < until or any(d == h.drum and abs(t - s) <= NEAR_SEC for d, s in self._last):
                continue
            self._last.append((h.drum, t))
            h.time, h.end = t, at + h.end
            e = drum_event(clock, "drums", h)
            out.append(("drums", e.model_copy(update={**DRAFT, "id": event_id("draft", e.drum, e.start_sample)})))
        self._until = until
        return out

    def _chords(self, x: np.ndarray, at: float, now: int) -> list[Placed]:
        end = now / self.sr
        c = next((c for c in find_chords(x, self.sr, None) if c.start <= len(x) / self.sr - STEP_SEC / 2 < c.end), None)
        if c is None or c.root is None or c.confidence < SURE:
            self._chord = None
            return []
        old = self._chord
        if old and old.symbol == c.symbol:
            self._chord = old.model_copy(update={"end_sample": now, "end_sec": end, "confidence": max(old.confidence, c.confidence)})
        else:
            c.start, c.end = max(at + c.start, old.end_sec if old else 0.0), end
            e = chord_event(Clock(self.sr, now, None), "chords_harmony", c)
            self._chord = e.model_copy(update={**DRAFT, "id": event_id("draft", "chord", e.start_sample)})
        return [("chords_harmony", self._chord)]

    def _sounds(self, scores: np.ndarray, x: np.ndarray, first: int, now: int) -> list[Placed]:
        best = int(np.argmax(np.where(self._effects, scores, 0)))
        old = self._sound
        if old and scores[tagger.LABELS.index(old.tags[0].label)] >= LIKELY:
            sure = max(old.confidence, round(float(scores[tagger.LABELS.index(old.tags[0].label)]), 3))
            self._sound = old.model_copy(update={"end_sample": now, "end_sec": now / self.sr, "confidence": sure})
        elif scores[best] >= SURE:
            level = 20 * float(np.log10(np.sqrt(np.mean(x**2)) + 1e-9))
            tag = Tag(label=tagger.LABELS[best], confidence=round(float(scores[best]), 3), source="panns")
            e = sfx_event(Clock(self.sr, now, None), "sfx_foley", first / self.sr, now / self.sr, [tag], level, "panns")
            self._sound = e.model_copy(update={**DRAFT, "id": event_id("draft", "sound", now)})
        else:
            self._sound = None
        return [("sfx_foley", self._sound)] if self._sound else []
