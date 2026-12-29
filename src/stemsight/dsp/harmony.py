"""Chords and key, from the pitches that are really sounding rather than from raw spectrum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stemsight.models.basic_pitch import FRAME_SEC, LOWEST, NoteActivity, note_activity
from stemsight.schema import PITCH_CLASSES, Key
from stemsight.schema.models import ChordQuality

from .onsets import resample
from .rhythm import BeatGrid

SHAPES: dict[ChordQuality, tuple[int, ...]] = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
}  # fmt: skip
SUFFIX = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "sus2": "sus2", "sus4": "sus4", "dim": "dim", "aug": "aug"}
RARER = {"maj": 0.0, "min": 0.0}  # every other quality must beat a plain triad by this much
RARER_COST = 0.04
NO_CHORD = 0.72  # a single note scores 0.58 against its best chord, noise about 0.5
WEAKEST = 0.55  # measured: noise and drums stay below 0.38, real chords start at 0.92
ROOT_BONUS = 0.12
CHANGE_COST = 0.15
BASS_TOP = 55
STEP_SEC = 0.25  # used when there is no beat grid
_STATES: list[tuple[int, ChordQuality]] = [(r, q) for q in SHAPES for r in range(12)]
_TEMPLATES = np.array([[1.0 if (pc - r) % 12 in SHAPES[q] else 0.0 for pc in range(12)] for r, q in _STATES])
_TEMPLATES /= np.linalg.norm(_TEMPLATES, axis=1, keepdims=True)
_COST = np.array([RARER.get(q, RARER_COST) for _, q in _STATES])
_ROOTS = np.array([r for r, _ in _STATES])

# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Chord:
    start: float  # seconds
    end: float
    root: int | None
    quality: ChordQuality
    bass: int | None
    confidence: float

    @property
    def symbol(self) -> str:
        return chord_symbol(self.root, self.quality, self.bass)


def chord_symbol(root: int | None, quality: str, bass: int | None) -> str:
    if root is None:
        return "N"
    slash = f"/{PITCH_CLASSES[bass]}" if bass is not None and bass != root else ""
    return f"{PITCH_CLASSES[root]}{SUFFIX[quality]}{slash}"


def _fold(activity: np.ndarray) -> np.ndarray:
    """(frames, 88) to (frames, 12). Faint activity is dropped, since it is mostly overtones."""
    strong = np.where(activity > 0.25, activity, 0)
    out = np.zeros((len(activity), 12))
    for pc in range(12):
        out[:, pc] = strong[:, (pc - LOWEST) % 12 :: 12].max(axis=1)
    return out


def _bass(activity: np.ndarray, only_lowest: bool) -> np.ndarray:
    """Pitch classes of the bass: all low notes of a bass stem, or just the lowest note of a full mix."""
    if not only_lowest:
        return _fold(activity[:, : BASS_TOP - LOWEST])
    out = np.zeros((len(activity), 12))
    sounding = activity > 0.4
    frames = np.flatnonzero(sounding.any(1))
    lowest = np.argmax(sounding[frames], axis=1)
    out[frames, (lowest + LOWEST) % 12] = activity[frames, lowest]
    return out


def _segments(duration: float, grid: BeatGrid | None) -> tuple[np.ndarray, np.ndarray]:
    """Segment edges in seconds, and whether each segment starts a bar."""
    if grid is None:
        edges = np.arange(0, duration, STEP_SEC)
        return np.append(edges, duration), np.ones(len(edges), bool)
    beats = [(float(t), n == 1) for t, n in zip(grid.beats, grid.beat_numbers, strict=True) if t < duration - 0.05]
    if not beats or beats[0][0] > 0.05:
        beats.insert(0, (0.0, False))
    edges = np.array([0.0, *(t for t, _ in beats[1:]), duration])
    return edges, np.array([d for _, d in beats])


def _average(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    frames = np.clip(np.round(edges / FRAME_SEC).astype(int), 0, len(x))
    return np.array([x[a : max(a + 1, b)].mean(0) if a < len(x) else np.zeros(x.shape[1]) for a, b in zip(frames[:-1], frames[1:], strict=True)])


def find_chords(
    x: np.ndarray, sr: int, grid: BeatGrid | None, bass: np.ndarray | None = None, activity: NoteActivity | None = None
) -> list[Chord]:
    """Chords over the whole of mono audio `x`, with "none" where there is no harmony."""
    duration = len(x) / sr
    if duration < 0.1:
        return []
    act = activity or note_activity(resample(x, sr))
    low = act if bass is None else note_activity(resample(bass, sr))
    edges, bar_start = _segments(duration, grid)
    chroma = _average(_fold(act.note), edges)
    bass_chroma = _average(_bass(low.note, only_lowest=bass is None), edges)
    strength = np.linalg.norm(chroma, axis=1)
    unit = chroma / np.maximum(strength, 1e-9)[:, None]
    bass_unit = bass_chroma / np.maximum(np.linalg.norm(bass_chroma, axis=1), 1e-9)[:, None]

    fit = unit @ _TEMPLATES.T - _COST + ROOT_BONUS * bass_unit[:, _ROOTS]
    fit[strength < WEAKEST] = NO_CHORD - 0.02  # weak evidence neither starts a chord nor ends a fading one
    fit[strength < 0.1] = 0
    scores = np.hstack([fit, np.full((len(fit), 1), NO_CHORD)])
    path = _viterbi(scores, np.where(bar_start, 0.5, 1.0) * CHANGE_COST)

    out: list[Chord] = []
    first = 0
    for i in range(1, len(path) + 1):
        if i < len(path) and path[i] == path[first]:
            continue
        mean = scores[first:i].mean(0)
        odds = np.exp((mean - mean.max()) / 0.06)
        confidence = round(float(odds[path[first]] / odds.sum()), 3)
        if path[first] == len(_STATES):
            out.append(Chord(float(edges[first]), float(edges[i]), None, "none", None, confidence))
        else:
            root, quality = _STATES[path[first]]
            under = bass_unit[first:i].mean(0)
            note = int(np.argmax(under))
            other_bass = under[note] > 0.6 and under[note] > 2 * under[root]
            out.append(Chord(float(edges[first]), float(edges[i]), root, quality, note if other_bass else root, confidence))
        first = i
    return out


def _viterbi(scores: np.ndarray, change_cost: np.ndarray) -> np.ndarray:
    total, back = scores[0].copy(), np.zeros(scores.shape, int)
    for i in range(1, len(scores)):
        best = int(np.argmax(total))
        switch = total[best] - change_cost[i] > total
        back[i] = np.where(switch, best, np.arange(len(total)))
        total = np.where(switch, total[best] - change_cost[i], total) + scores[i]
    path = np.empty(len(scores), int)
    path[-1] = int(np.argmax(total))
    for i in range(len(scores) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def find_key(x: np.ndarray, sr: int, activity: NoteActivity | None = None) -> Key | None:
    """Best-matching major or minor key, or None when nothing tonal is sounding."""
    if len(x) < sr:
        return None
    return key_of(pitch_classes(activity or note_activity(resample(x, sr))))


def pitch_classes(activity: NoteActivity) -> np.ndarray:
    """(frames, 12)"""
    return _fold(activity.note)


def key_of(chroma: np.ndarray) -> Key | None:
    if not len(chroma) or np.mean(chroma.max(1) > 0.4) < 0.1:
        return None
    total = chroma.sum(0)
    fits = []
    for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
        fits += [(float(np.corrcoef(total, np.roll(profile, k))[0, 1]), k, mode) for k in range(12)]
    fits.sort(reverse=True)
    best, runner_up = fits[0], fits[1]
    if best[0] < 0.4:
        return None
    confidence = float(np.clip(best[0], 0, 1) * np.clip(0.4 + 6 * (best[0] - runner_up[0]), 0, 1))
    return Key(tonic=PITCH_CLASSES[best[1]], mode=best[2], confidence=round(confidence, 3))  # type: ignore[arg-type]
