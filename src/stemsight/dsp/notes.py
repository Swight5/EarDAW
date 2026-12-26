"""Turns audio into notes with start, length, pitch, velocity and bends."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

from stemsight.audit.coverage import runs
from stemsight.models.basic_pitch import FRAME_SEC, LOWEST, NoteActivity, note_activity

from .onsets import RATE, attack_time, resample

ONSET, FRAME, SUSTAINED = 0.45, 0.3, 0.45
MAX_GAP = 7  # frames a note may dip below FRAME and still be the same note
MIN_FRAMES = 5
WEAKEST = 0.35  # average note probability
BEND_HOP = 0.01
MIN_LEVEL = 10 ** (-60 / 20)


@dataclass
class Note:
    start: float  # seconds
    end: float
    pitch: int
    velocity: int = 64
    confidence: float = 0.0
    bends: list[tuple[float, float]] = field(default_factory=list)  # (seconds after start, cents)


@dataclass
class _Segment:
    start: int  # frames
    end: int
    pitch: int
    onset: float
    strength: float
    path: list[int] = field(default_factory=list)  # pitches this segment glides through


def _segments(act: NoteActivity) -> list[_Segment]:
    onset, note = act.onset, act.note
    peaks = (onset == maximum_filter1d(onset, 5, axis=0)) & (onset >= ONSET)
    claimed = np.zeros(note.shape, bool)
    out = []
    for p in range(88):
        starts = np.flatnonzero(peaks[:, p])
        starts = starts[np.concatenate([[True], np.diff(starts) >= 4])] if len(starts) else starts
        limits = np.append(starts, len(note))[1:]
        for s, limit in zip(starts, limits, strict=True):
            e, t = s, s
            while t < limit and t - e < MAX_GAP:
                if note[t, p] >= FRAME:
                    e = t + 1
                t += 1
            if e - s >= MIN_FRAMES and note[s:e, p].mean() >= WEAKEST:
                out.append(_Segment(int(s), int(e), p + LOWEST, float(onset[s, p]), float(note[s:e, p].mean())))
                claimed[max(0, s - 3) : e + 3, p] = True
        for s, e in runs((note[:, p] >= SUSTAINED) & ~claimed[:, p], max_gap=3):
            if e - s >= 2 * MIN_FRAMES:  # sound with no clear attack, such as a slide or a swell
                out.append(_Segment(s, e, p + LOWEST, 0.0, float(note[s:e, p].mean())))
    return sorted(out, key=lambda n: (n.start, n.pitch))


def _hz(pitch: float) -> float:
    return float(440 * 2 ** ((pitch - 69) / 12))


def _level(y: np.ndarray, a: float, b: float, pitch: int | None, offset: float = 0.0) -> float:
    """dB level between two times, of everything or only of one pitch's first five partials.

    The pitch may be up to 50 cents off, so vibrato does not read as a change in level. `offset` measures
    between the partials instead: 0.5 is halfway from one to the next.
    """
    seg = y[max(0, int(a * RATE)) : max(0, int(b * RATE))].astype(np.float64)
    if len(seg) < 32:
        return -90.0
    if pitch is None:
        return float(10 * np.log10(np.mean(seg**2) + 1e-9))
    w = np.hanning(len(seg))
    partials = np.arange(1, 6) + offset
    partials = partials[partials * _hz(pitch) < RATE / 2.2]
    f = np.outer(_hz(pitch) * 2 ** (np.array([-50, -25, 0, 25, 50]) / 1200), partials)
    waves = np.exp(-2j * np.pi * f[..., None] * np.arange(len(seg)) / RATE)
    power = np.sum(np.abs(waves @ (seg * w)) ** 2, axis=1).max() / w.sum() ** 2
    return float(10 * np.log10(power + 1e-9))


def _struck(y: np.ndarray, frame: int, pitch: int, own_partials: bool) -> bool:
    """Whether the level steps up at this moment, rather than carrying on or fading."""
    t, w = frame * FRAME_SEC, max(0.045, 4 / _hz(pitch))
    who = pitch if own_partials else None
    after = max(_level(y, t + d, t + d + w, who) for d in (0.0, 0.03))
    return after - _level(y, t - w, t, who) > 1.5


def _tonal(y: np.ndarray, start: float, end: float, pitch: int) -> bool:
    """Whether the partials stand clear of the spectrum between them, which noise cannot do."""
    b = max(start + 0.08, min(end, start + 0.25))
    between = min(_level(y, start, b, pitch, o) for o in (0.27, 0.41, 0.5))  # several, as other notes may sit on one
    return _level(y, start, b, pitch) - between > 6


def _join_repeats(segments: list[_Segment], y: np.ndarray) -> list[_Segment]:
    """The network often re-triggers inside a low note. Keep a repeat only if the note really gets louder.

    Nobody strikes the same note twice within 70 ms: there the first is only a hint of the second's attack.
    """
    out: list[_Segment] = []
    latest: dict[int, _Segment] = {}
    for n in segments:
        m = latest.get(n.pitch)
        if m and n.start - m.start <= 6 and m.end - m.start <= 8:
            m.start, m.end, m.onset, m.strength = n.start, max(m.end, n.end), max(m.onset, n.onset), n.strength
        elif m and n.start - m.end <= 3 and not _struck(y, n.start, n.pitch, own_partials=True):
            m.strength = (m.strength * (m.end - m.start) + n.strength * (n.end - n.start)) / max(1, m.end - m.start + n.end - n.start)
            m.end = max(m.end, n.end)
        else:
            out.append(n)
            latest[n.pitch] = n
    return out


def _drop_overtones(segments: list[_Segment]) -> list[_Segment]:
    """Remove notes that are really an overtone of a lower note.

    Measured on synthetic notes: false octaves reach at most 0.75 of the lower note's strength, real ones 0.98.
    """
    out = []
    for n in segments:
        ghost = False
        for m in segments:
            if m is n or n.pitch - m.pitch not in (12, 19, 24, 28, 31, 34, 36):
                continue
            together = abs(n.start - m.start) <= 4 and n.strength < 0.8 * m.strength
            inside = n.onset == 0 and m.start <= n.start and n.end <= m.end + 4 and n.strength < 1.3 * m.strength
            ghost = ghost or together or inside
        if not ghost:
            out.append(n)
    return out


def _join_glides(segments: list[_Segment], y: np.ndarray) -> list[_Segment]:
    """A pitch that slides appears as neighbouring notes in a row. Rejoin them when nothing was struck again."""
    out: list[_Segment] = []
    for n in segments:
        n.path = [n.pitch]
        for m in reversed(out[-12:]):
            touching = -30 <= n.start - m.end <= 6 and n.start > m.start + 4 and n.end > m.end
            if touching and abs(n.pitch - m.path[-1]) == 1 and not _struck(y, n.start, n.pitch, own_partials=False):
                m.strength = (m.strength * (m.end - m.start) + n.strength * (n.end - n.start)) / (m.end - m.start + n.end - n.start)
                m.end = n.end
                m.path.append(n.pitch)
                break
        else:
            out.append(n)
    return out


def pitch_curve(y: np.ndarray, start: float, end: float, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """(MIDI pitch, partial level) every 10 ms between two times, searching from `low` to `high`."""
    win = int(np.clip(8 * RATE / _hz(low), 1024, 4096))
    times = np.arange(start, max(end, start + BEND_HOP), BEND_HOP)
    centres = (times * RATE).astype(int)
    padded = np.pad(y[max(0, centres[0] - win) : centres[-1] + win], win)
    offset = max(0, centres[0] - win) - win
    frames = np.stack([padded[c - offset - win // 2 : c - offset - win // 2 + win] for c in centres])
    mag = np.sqrt(np.abs(np.fft.rfft(frames * np.hanning(win), 8192, axis=1)))
    grid = np.arange(low, high + 0.05, 0.1)
    freqs = 440 * 2 ** ((grid - 69) / 12)
    total = np.zeros((len(times), len(grid)))
    for k in range(1, 9):
        bins = freqs * k * 8192 / RATE
        if bins[-1] >= mag.shape[1] - 2:
            break
        i = bins.astype(int)
        total += (mag[:, i] * (1 - bins + i) + mag[:, i + 1] * (bins - i)) / np.sqrt(k)
    best = np.argmax(total, axis=1)
    inner = np.clip(best, 1, len(grid) - 2)
    a, b, c = (total[np.arange(len(best)), inner + d] for d in (-1, 0, 1))
    curve = a - 2 * b + c
    shift = np.where((best == inner) & (curve < 0), 0.5 * (a - c) / np.where(curve < 0, curve, -1), 0)
    return grid[best] + 0.1 * shift, total[np.arange(len(best)), best]


def _simplify(t: np.ndarray, v: np.ndarray, tolerance: float) -> list[int]:
    """Ramer-Douglas-Peucker: the fewest points whose straight lines stay within `tolerance`."""
    keep, stack = {0, len(t) - 1}, [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line = v[a] + (v[b] - v[a]) * (t[a + 1 : b] - t[a]) / (t[b] - t[a])
        gap = np.abs(v[a + 1 : b] - line)
        i = int(np.argmax(gap))
        if gap[i] > tolerance:
            keep.add(a + 1 + i)
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return sorted(keep)


def _bends(y: np.ndarray, note: Note, path: list[int]) -> list[tuple[float, float]]:
    if note.end - note.start < 0.08:
        return []
    midi, level = pitch_curve(y, note.start + 0.02, note.end - 0.02, min(path) - 0.8, max(path) + 0.8)
    audible = np.flatnonzero(level > 0.35 * level.max())  # the tail has faded, and silence has no pitch
    cents = median_filter((midi[: audible[-1] + 1] - note.pitch) * 100, 5, mode="nearest")
    if len(cents) < 5 or np.percentile(np.abs(cents), 80) < 25 and np.ptp(cents[1:-1]) < 50:
        return []
    t = np.arange(len(cents)) * BEND_HOP + 0.02
    return [(round(float(t[i]), 3), round(float(cents[i]), 1)) for i in _simplify(t, cents, 6.0)]


def _levels(y: np.ndarray, notes: list[Note]) -> np.ndarray:
    """Loudness of each note's own first partials, in dB, just after it starts."""
    out = np.empty(len(notes))
    for i, n in enumerate(notes):
        c = int((n.start + 0.01) * RATE)
        seg = y[c : c + 2048]
        spec = np.abs(np.fft.rfft(np.pad(seg, (0, 2048 - len(seg))) * np.hanning(2048)))
        f = _hz(n.pitch) * 2048 / RATE
        parts = [spec[max(0, int(f * k * 0.97)) : int(f * k * 1.03) + 2] for k in (1, 2, 3)]
        out[i] = 20 * np.log10(np.sqrt(sum(float(p.max(initial=0)) ** 2 for p in parts)) / 512 + 1e-9)
    return out


def transcribe(x: np.ndarray, sr: int, low: int = 21, high: int = 108, activity: NoteActivity | None = None) -> list[Note]:
    """Notes in mono audio, sorted by start. Pass `activity` to reuse a model run on the same audio."""
    y = resample(x, sr)
    if len(y) < 0.05 * RATE or np.max(np.abs(y)) < MIN_LEVEL:
        return []
    act = activity or note_activity(y)
    notes, paths = [], []
    for s in _join_glides(_drop_overtones(_join_repeats(_segments(act), y)), y):
        if not low <= s.pitch <= high:
            continue
        t = s.start * FRAME_SEC
        if np.max(np.abs(y[int(t * RATE) : int(s.end * FRAME_SEC * RATE)]), initial=0) < MIN_LEVEL:
            continue  # the model rescales each window, so it can hear notes in near-silence
        period = 1 / _hz(s.pitch)
        attack = attack_time(y, RATE, t, 0.035, 0.035 + 2 * period, smooth_ms=int(np.ceil(1000 * period)))
        start = t if attack is None else attack
        if not _tonal(y, start, s.end * FRAME_SEC, s.pitch):
            continue
        notes.append(Note(start, max(start + 0.03, s.end * FRAME_SEC), s.pitch, confidence=round(float(np.clip(max(s.onset, 0.5 * s.strength) * 0.5 + s.strength * 0.5, 0, 1)), 3)))
        paths.append(s.path)
    kept: dict[int, int] = {}
    for i in sorted(range(len(notes)), key=lambda i: notes[i].start):
        j = kept.get(notes[i].pitch)
        if j is not None and notes[i].start - notes[j].start < 0.07:  # the first was only a hint of this attack
            notes[i].end = max(notes[i].end, notes[j].end)
            notes[j].end = 0.0
        kept[notes[i].pitch] = i
    pairs = [(n, path) for n, path in zip(notes, paths, strict=True) if n.end > 0]
    notes, paths = [n for n, _ in pairs], [path for _, path in pairs]
    levels = _levels(y, notes)
    for n, path, level in zip(notes, paths, levels, strict=True):
        n.velocity = int(np.clip(round(127 * 10 ** ((level - levels.max()) / 40)), 1, 127))
        n.bends = _bends(y, n, path)
    return sorted(notes, key=lambda n: (n.start, n.pitch))
