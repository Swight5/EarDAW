"""Splits the "other" stem into a melody and its harmony, using the notes already found in it."""

from __future__ import annotations

import bisect
from collections.abc import Sequence

import librosa
import numpy as np

from stemsight.dsp.blocks import process_blocks
from stemsight.dsp.notes import Note

TOGETHER_SEC = 0.05  # notes starting this close belong to one chord
MIN_NOTES = 4
MIN_ALONE = 0.3  # share of top notes that must start by themselves before the top line counts as a melody
NEAR_SEC = 1.6  # a top note inside a chord joins the melody only if the tune is running this close to it
PARTIALS = 24


def find_melody(notes: Sequence[Note]) -> list[int]:
    """Indices of the notes that form an independent top line. Empty when the top notes just belong to chords."""
    order = sorted(range(len(notes)), key=lambda i: notes[i].start)
    starts = [notes[i].start for i in order]
    longest = max((n.end - n.start for n in notes), default=0.0)
    top, alone = [], []
    for i in order:
        n = notes[i]
        covered, until, partners = 0.0, n.start, 0
        for j in order[bisect.bisect_left(starts, n.start - longest) : bisect.bisect_left(starts, n.end)]:
            m = notes[j]
            if j == i or m.end <= n.start:
                continue
            partners += abs(m.start - n.start) < TOGETHER_SEC
            if m.pitch > n.pitch:  # add up the time any higher note covers, counting overlaps once
                a, b = max(m.start, until), min(m.end, n.end)
                covered, until = covered + max(0.0, b - a), max(until, b)
        if covered < 0.5 * (n.end - n.start):
            top.append(i)
            if not partners:
                alone.append(i)
    if len(top) < MIN_NOTES or len(alone) < max(2, MIN_ALONE * len(top)):
        return []

    # Keep the tune's own notes and the chord-top notes it passes through.
    moving = sorted(notes[i].start for i in alone)
    keep = set(alone)
    for i in top:
        k = bisect.bisect_left(moving, notes[i].start)
        near = [abs(t - notes[i].start) for t in moving[max(0, k - 1) : k + 1]]
        if near and min(near) < NEAR_SEC:
            keep.add(i)
    return sorted(keep)


def _pitch_at(note: Note, t: np.ndarray) -> np.ndarray:
    """Frequency of a note at times `t`, following its bends."""
    cents = np.interp(t - note.start, [b[0] for b in note.bends], [b[1] for b in note.bends]) if note.bends else 0.0
    return 440.0 * 2.0 ** ((note.pitch - 69 + np.asarray(cents) / 100) / 12) * np.ones(len(t))


def _template(notes: Sequence[Note], at: np.ndarray, bins: int, bin_hz: float) -> np.ndarray:
    """Expected power of `notes` in each cell: partials that weaken with height, about four bins wide."""
    out = np.zeros((bins, len(at)), np.float32)
    lobe = np.array([0.1, 0.6, 1.0, 0.6, 0.1], np.float32)
    for n in notes:
        frames = np.flatnonzero((at > n.start - 0.03) & (at < n.end + 0.12))
        if not len(frames):
            continue
        hz = _pitch_at(n, at[frames])
        loud = (n.velocity / 127) ** 2  # velocity is 40 log10 of amplitude
        for k in range(1, PARTIALS + 1):
            centre = np.rint(k * hz / bin_hz).astype(int)
            if centre.min() + 3 > bins:
                break
            for d, w in zip(range(-2, 3), lobe, strict=True):
                b = np.clip(centre + d, 0, bins - 1)
                out[b, frames] = np.maximum(out[b, frames], (loud * w / k) ** 2)
    return out


def split_melody(other: np.ndarray, melody: Sequence[Note], harmony: Sequence[Note], sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(melody, everything else) as (channels, frames). The two always add up to `other`."""
    size = 2 ** round(np.log2(0.093 * sr))
    hop = size // 4

    def lift(chunk: np.ndarray, start: int) -> dict[str, np.ndarray]:
        n = chunk.shape[-1]
        x = np.pad(chunk, ((0, 0), (0, max(0, size - n))))
        spec = librosa.stft(x, n_fft=size, hop_length=hop)
        at = (np.arange(spec.shape[-1]) * hop + start) / sr
        lo, hi = at[0] - 1, at[-1] + 1
        tune = _template([m for m in melody if m.end > lo and m.start < hi], at, spec.shape[1], sr / size)
        rest = _template([m for m in harmony if m.end > lo and m.start < hi], at, spec.shape[1], sr / size)
        mask = tune / (tune + rest + 1e-7)
        return {"melody": librosa.istft(spec * mask, hop_length=hop, n_fft=size, length=x.shape[-1])[:, :n]}

    lead = process_blocks(other, lift, 45 * sr, sr // 2)["melody"].astype(np.float32)
    return lead, (other - lead).astype(np.float32)
