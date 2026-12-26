"""Turns what the DSP code found into schema events, with every time inside the recording."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from stemsight.dsp.drums import DrumHit
from stemsight.dsp.harmony import Chord
from stemsight.dsp.notes import Note
from stemsight.dsp.rhythm import BeatGrid
from stemsight.schema import (
    PITCH_CLASSES,
    ChordEvent,
    DrumEvent,
    Event,
    NoteEvent,
    PitchBend,
    Position,
    SfxEvent,
    Tag,
    UnclassifiedEvent,
    event_id,
)


class Clock:
    """Converts seconds to samples and bar positions for one recording."""

    def __init__(self, sample_rate: int, n_samples: int, grid: BeatGrid | None):
        self.sr, self.n, self.grid = sample_rate, n_samples, grid

    def position(self, sample: int) -> Position | None:
        return self.grid.position(sample) if self.grid else None

    def span(self, start: float, end: float) -> dict[str, Any]:
        a = min(max(0, round(start * self.sr)), self.n)
        b = min(max(a, round(end * self.sr)), self.n)
        return {"start_sample": a, "end_sample": b, "start_sec": a / self.sr, "end_sec": b / self.sr, "position": self.position(a)}


def note_event(clock: Clock, track: str, n: Note) -> NoteEvent:
    t = clock.span(n.start, n.end)
    return NoteEvent(
        id=event_id("note", track, t["start_sample"], n.pitch),
        **t,
        confidence=n.confidence,
        source="basic_pitch",
        midi_pitch=n.pitch,
        velocity=n.velocity,
        pitch_bends=[PitchBend(offset_sec=o, cents=c) for o, c in n.bends],
    )


def chord_event(clock: Clock, track: str, c: Chord) -> ChordEvent:
    t = clock.span(c.start, c.end)
    return ChordEvent(
        id=event_id("chord", track, t["start_sample"], c.symbol),
        **t,
        confidence=c.confidence,
        source="chord_viterbi",
        symbol=c.symbol,
        root=None if c.root is None else PITCH_CLASSES[c.root],
        quality=c.quality,
        bass=None if c.bass is None else PITCH_CLASSES[c.bass],
    )


def drum_event(clock: Clock, track: str, h: DrumHit) -> DrumEvent:
    t = clock.span(h.time, h.end)
    return DrumEvent(id=event_id("drum", track, t["start_sample"], h.drum), **t, confidence=h.confidence, source="drum_bands", drum=h.drum, velocity=h.velocity)


def sfx_event(clock: Clock, track: str, start: float, end: float, tags: Sequence[Tag], level: float, source: str) -> SfxEvent:
    t = clock.span(start, end)
    return SfxEvent(id=event_id("sfx", track, t["start_sample"], tags[0].label), **t, confidence=tags[0].confidence, source=source, tags=list(tags), level_dbfs=round(level, 2))


def unclassified_event(clock: Clock, track: str, start: float, end: float, reason: Any, level: float, centroid: float, tags: Sequence[Tag]) -> UnclassifiedEvent:
    t = clock.span(start, end)
    return UnclassifiedEvent(
        id=event_id("unclassified", track, t["start_sample"], reason),
        **t,
        confidence=tags[0].confidence if tags else 0.0,
        source="coverage_audit" if reason == "uncovered_stem_energy" else "residual_audit" if reason == "significant_residual" else "effect_finder",
        reason=reason,
        level_dbfs=round(level, 2),
        spectral_centroid_hz=round(centroid, 1),
        nearest_tags=list(tags),
    )


def finish(events: list[Event]) -> list[Event]:
    """Sorted, final and with unique IDs."""
    events.sort(key=lambda e: (e.start_sample, e.type, getattr(e, "midi_pitch", 0)))
    seen: set[str] = set()
    for e in events:
        k = 0
        while e.id in seen:
            k += 1
            e.id = event_id(e.id, k)
        seen.add(e.id)
        e.status = "locked"
    return events
