"""Writes tracks as MIDI. Tempo follows the detected beats, so notes keep their real time and bars line up."""
# symusic builds its classes at run time, so type checkers cannot see their attributes.
# pyright: reportAttributeAccessIssue=false

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from stemsight.dsp.rhythm import BeatGrid
from stemsight.schema import ChordEvent, DrumEvent, NoteEvent, Track

TICKS = 480
BEND_RANGE = 12  # semitones
DRUM_NOTES = {"kick": 36, "snare": 38, "hihat": 42, "tom": 47, "cymbal": 49, "other": 56}
PROGRAMS = {"bass": 33, "chords_harmony": 0, "melody_lead": 80, "vocals": 53}


def _tempo_map(grid: BeatGrid | None) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """(seconds, ticks, [(tick, beats per bar)]) at every beat, starting from zero."""
    if grid is None or len(grid.beats) < 2:
        return np.array([0.0, 60.0]), np.array([0, 120 * TICKS]), [(0, 4)]
    beats = grid.beats
    period = float(np.median(np.diff(beats)))
    before = max(1, round(beats[0] / period)) if beats[0] > 0.02 else 0
    sec = np.concatenate([[0.0], beats]) if before else np.concatenate([[0.0], beats[1:]])
    ticks = np.concatenate([[0], (before + np.arange(len(beats))) * TICKS]) if before else np.arange(len(beats)) * TICKS
    sec, ticks = np.append(sec, sec[-1] + beats[-1] - beats[-2]), np.append(ticks, ticks[-1] + TICKS)
    downbeats = np.flatnonzero(grid.beat_numbers == 1)
    pickup = before + (int(downbeats[0]) if len(downbeats) else 0)
    bars = [(0, grid.numerator)] if pickup % grid.numerator == 0 else [(0, min(32, pickup)), (pickup * TICKS, grid.numerator)]
    return sec, ticks, bars


def write_midi(path: Path, tracks: Sequence[Track], grid: BeatGrid | None) -> bool:
    """Write every track that has notes or drum hits. Returns False, writing nothing, when none has."""
    from symusic import ControlChange, Note, PitchBend, Score, Tempo, TextMeta, TimeSignature
    from symusic import Track as MidiTrack

    sec, ticks, bars = _tempo_map(grid)
    slope = (ticks[-1] - ticks[-2]) / (sec[-1] - sec[-2])

    def at(t: float) -> int:
        beyond = max(0.0, t - sec[-1])
        return int(round(float(np.interp(t, sec, ticks)) + beyond * slope))

    score = Score(TICKS)
    last = 0.0
    for a, b, ta, tb in zip(sec[:-1], sec[1:], ticks[:-1], ticks[1:], strict=True):
        qpm = 60 * (tb - ta) / TICKS / (b - a)
        if abs(qpm - last) > 1e-6:
            score.tempos.append(Tempo(int(ta), qpm=float(qpm)))
            last = qpm
    for tick, beats in bars:
        score.time_signatures.append(TimeSignature(int(tick), int(beats), 4))

    for t in tracks:
        notes = [e for e in t.events if isinstance(e, NoteEvent)]
        hits = [e for e in t.events if isinstance(e, DrumEvent)]
        for c in t.events:
            if isinstance(c, ChordEvent):
                score.markers.append(TextMeta(at(c.start_sec), c.symbol))
        if not notes and not hits:
            continue
        out = MidiTrack(name=t.name, program=PROGRAMS.get(t.role, 0), is_drum=bool(hits))
        for e in hits:
            out.notes.append(Note(at(e.start_sec), max(1, at(e.end_sec) - at(e.start_sec)), DRUM_NOTES[e.drum], e.velocity))
        following: dict[int, float] = {}  # one channel cannot hold the same pitch twice at once
        for e in sorted(notes, key=lambda e: -e.start_sec):
            end = min(e.end_sec, following.get(e.midi_pitch, e.end_sec))
            following[e.midi_pitch] = e.start_sec
            out.notes.append(Note(at(e.start_sec), max(1, at(end) - at(e.start_sec)), e.midi_pitch, e.velocity))
        out.notes.sort()
        alone = [e for e in notes if e.pitch_bends and not any(o is not e and o.start_sec < e.end_sec and o.end_sec > e.start_sec for o in notes)]
        if alone:  # a bend moves the whole channel, so only notes that sound alone may use one
            for number, value in ((101, 0), (100, 0), (6, BEND_RANGE), (38, 0)):
                out.controls.append(ControlChange(0, number, value))
            for e in alone:
                offsets, cents = [b.offset_sec for b in e.pitch_bends], [b.cents for b in e.pitch_bends]
                for s in np.arange(0, e.end_sec - e.start_sec, 0.01):
                    value = float(np.interp(s, offsets, cents)) / 100 / BEND_RANGE * 8192
                    out.pitch_bends.append(PitchBend(at(e.start_sec + s), int(np.clip(round(value), -8192, 8191))))
                out.pitch_bends.append(PitchBend(at(e.end_sec), 0))
        score.tracks.append(out)
    if not score.tracks:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(path))
    return True
