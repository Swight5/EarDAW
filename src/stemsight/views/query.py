"""Finds events by what they are: "where is the snare", "every Em", "when do they say hello"."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from stemsight.schema import (
    ChordEvent,
    Drum,
    DrumEvent,
    Event,
    NoteEvent,
    Scene,
    SfxEvent,
    SpeechEvent,
    UnclassifiedEvent,
)

from .select import bar_span, select

EventType = Literal["note", "chord", "drum_hit", "sfx", "speech", "unclassified"]
_FLAT = {"Cb": "B", "Db": "C#", "Eb": "D#", "Fb": "E", "Gb": "F#", "Ab": "G#", "Bb": "A#", "E#": "F", "B#": "C"}
_QUALITY = {"": "", "maj": "", "major": "", "min": "m", "minor": "m", "m": "m", "-": "m", "7": "7", "dom7": "7", "maj7": "maj7", "major7": "maj7", "Δ": "maj7", "min7": "m7", "m7": "m7", "-7": "m7", "minor7": "m7", "sus2": "sus2", "sus4": "sus4", "sus": "sus4", "dim": "dim", "°": "dim", "o": "dim", "aug": "aug", "+": "aug"}  # fmt: skip
_CHORD = re.compile(r"([A-Ga-g])([#b♯♭]?)\s*([^/]*?)\s*(?:/\s*([A-Ga-g])([#b♯♭]?))?")


@dataclass(frozen=True, slots=True)
class Query:
    """Everything that is set must hold. What is not set does not matter."""

    type: EventType | None = None
    tag: str | None = None  # part of the name of a sound
    chord: str | None = None
    text: str | None = None  # words that follow each other in speech
    drum: Drum | None = None
    pitch_min: int | None = None
    pitch_max: int | None = None
    track: str | None = None
    bars: tuple[int, int] | None = None
    min_confidence: float = 0.0


@dataclass(frozen=True, slots=True)
class Match:
    track: str
    event: Event
    words: tuple[int, int] | None = None  # which words of a speech event were asked for


def _root(letter: str, sign: str) -> str:
    name = letter.upper() + {"♯": "#", "♭": "b"}.get(sign, sign)
    return _FLAT.get(name, name)


def chord_name(text: str) -> str | None:
    """A chord the way projects spell it, "A#m" for "Bb minor", or None when it is no chord they can hold."""
    text = text.strip()
    if text.lower() in ("n", "no chord", "none"):
        return "N"
    m = _CHORD.fullmatch(text)
    if not m:
        return None
    ending = "maj7" if m[3] in ("M7", "Maj7") else "" if m[3] == "M" else m[3].lower()
    if ending not in _QUALITY:
        return None
    return _root(m[1], m[2]) + _QUALITY[ending] + (f"/{_root(m[4], m[5])}" if m[4] else "")


def _letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _said(e: SpeechEvent, wanted: list[str]) -> Iterator[tuple[int, int] | None]:
    if not e.words:
        have = [w for w in map(_letters, e.text.split()) if w]
        if any(have[i : i + len(wanted)] == wanted for i in range(len(have))):
            yield None
        return
    have = [_letters(w.text) for w in e.words]
    i = 0
    while i < len(have):
        if have[i : i + len(wanted)] == wanted:
            yield i, i + len(wanted)
            i += len(wanted)
        else:
            i += 1


def _types(q: Query) -> set[str] | None:
    """The kinds of event that the question can be about."""
    implied: dict[str, set[str]] = {}
    if q.type:
        implied["type"] = {q.type}
    if q.tag is not None:
        implied["tag"] = {"sfx", "unclassified"}
    if q.chord is not None:
        implied["chord"] = {"chord"}
    if q.text is not None:
        implied["text"] = {"speech"}
    if q.drum is not None:
        implied["drum"] = {"drum_hit"}
    if q.pitch_min is not None or q.pitch_max is not None:
        implied["pitch"] = {"note"}
    if not implied:
        return None
    out = set.intersection(*implied.values())
    if not out:
        raise ValueError(f"no event can match {' and '.join(implied)} at the same time; ask for them one by one")
    return out


def find(scene: Scene, q: Query) -> list[Match]:
    """Matching events, first to last."""
    types = _types(q)
    low, high = q.pitch_min or 0, 127 if q.pitch_max is None else q.pitch_max
    if low > high:
        raise ValueError(f"pitch_min {low} is above pitch_max {high}")
    chord = chord_name(q.chord) if q.chord is not None else None
    if q.chord is not None and chord is None:
        raise ValueError(f"{q.chord!r} is not a chord this can look for; write it like Em, G, F#7 or Bbmaj7")
    said = [w for w in map(_letters, q.text.split()) if w] if q.text is not None else []
    if q.text is not None and not said:
        raise ValueError("text needs at least one word to look for")
    tag = q.tag.casefold().strip() if q.tag is not None else None

    start, end = bar_span(scene, q.bars) if q.bars else (0.0, float("inf"))

    def sounds(e: SpeechEvent, words: tuple[int, int] | None) -> bool:
        """One phrase can run through many bars, so its words have to be looked at one by one."""
        return words is None or (e.words[words[0]].start_sec < end and max(w.end_sec for w in e.words[slice(*words)]) > start)

    out: list[Match] = []
    for track, events in select(scene, [q.track] if q.track else None, q.bars, types, q.min_confidence).items():
        for e in events:
            if isinstance(e, SpeechEvent) and said:
                out += [Match(track, e, words) for words in _said(e, said) if sounds(e, words)]
                continue
            if isinstance(e, NoteEvent) and not low <= e.midi_pitch <= high:
                continue
            if chord and not (isinstance(e, ChordEvent) and chord_name(e.symbol) == chord):
                continue
            if q.drum and not (isinstance(e, DrumEvent) and e.drum == q.drum):
                continue
            if tag is not None:
                names = e.tags if isinstance(e, SfxEvent) else e.nearest_tags if isinstance(e, UnclassifiedEvent) else []
                if not any(tag in t.label.casefold() for t in names):
                    continue
            out.append(Match(track, e))
    return sorted(out, key=lambda m: (m.event.words[m.words[0]].start_sample if m.words and isinstance(m.event, SpeechEvent) else m.event.start_sample, m.track, m.event.id))
