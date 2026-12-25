"""Deterministic ground-truth audio. Every generator returns the audio and exactly what is in it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 44100


def midi_hz(pitch: float) -> float:
    return 440.0 * 2.0 ** ((pitch - 69) / 12)


def place(out: np.ndarray, x: np.ndarray, at_sec: float, sr: int = SR) -> None:
    i = int(round(at_sec * sr))
    n = min(len(x), len(out) - i)
    if n > 0:
        out[i : i + n] += x[:n]


def fade(x: np.ndarray, sr: int = SR, ms: float = 5) -> np.ndarray:
    n = min(int(sr * ms / 1000), len(x) // 2)
    x = x.copy()
    if n:
        ramp = np.linspace(0, 1, n)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def tone(pitch: float, sec: float, amp: float = 0.2, partials: int = 6, sr: int = SR, bend_semitones: float = 0.0) -> np.ndarray:
    """Harmonic note with a plucked envelope; `bend_semitones` glides linearly over the note."""
    t = np.arange(int(sec * sr)) / sr
    f = midi_hz(pitch) * 2 ** (bend_semitones * t / max(sec, 1e-9) / 12)
    phase = 2 * np.pi * np.cumsum(f) / sr
    x = sum(np.sin(k * phase) / k**1.5 for k in range(1, partials + 1))
    return fade(amp * np.asarray(x) * np.exp(-1.2 * t / max(sec, 1e-9)), sr)


def click_track(bpm: float, sec: float, sr: int = SR, accent: int = 4, start: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros(int(sec * sr))
    beats = np.arange(start, sec - 0.05, 60 / bpm)
    t = np.arange(int(0.03 * sr)) / sr
    for i, b in enumerate(beats):
        f, a = (1800, 0.9) if i % accent == 0 else (1200, 0.6)
        place(out, a * np.sin(2 * np.pi * f * t) * np.exp(-t * 180), b, sr)
    return out, beats


def kick(sr: int = SR) -> np.ndarray:
    t = np.arange(int(0.25 * sr)) / sr
    f = 50 + 110 * np.exp(-t * 35)
    return 0.9 * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 16)


def _noise(n: int, lo: float, hi: float, seed: int, sr: int) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    x = np.random.default_rng(seed).standard_normal(n)
    y = sosfilt(butter(4, [lo, min(hi, sr / 2 * 0.98)], "bandpass", fs=sr, output="sos"), x)
    return y / np.max(np.abs(y))


def snare(sr: int = SR) -> np.ndarray:
    n = int(0.2 * sr)
    t = np.arange(n) / sr
    return 0.45 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) + 0.5 * _noise(n, 900, 9000, 1, sr) * np.exp(-t * 22)


def hihat(sr: int = SR) -> np.ndarray:
    n = int(0.06 * sr)
    return 0.35 * _noise(n, 7500, 18000, 2, sr) * np.exp(-np.arange(n) / sr * 80)


def tom(sr: int = SR) -> np.ndarray:
    t = np.arange(int(0.4 * sr)) / sr
    f = 130 + 40 * np.exp(-t * 20)
    return 0.7 * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 9)


def cymbal(sr: int = SR) -> np.ndarray:
    n = int(1.2 * sr)
    return 0.4 * _noise(n, 4000, 17000, 3, sr) * np.exp(-np.arange(n) / sr * 3)


DRUMS = {"kick": kick, "snare": snare, "hihat": hihat, "tom": tom, "cymbal": cymbal}


def drum_loop(bpm: float = 120, bars: int = 4, sr: int = SR, fill: bool = False) -> tuple[np.ndarray, list[tuple[float, str]]]:
    beat = 60 / bpm
    out = np.zeros(int((bars * 4 * beat + 1.5) * sr))
    hits: list[tuple[float, str]] = []
    for bar in range(bars):
        t0 = bar * 4 * beat
        hits += [(t0 + b * beat, "kick") for b in (0, 2)] + [(t0 + b * beat, "snare") for b in (1, 3)]
        hits += [(t0 + (e + 0.5) * beat, "hihat") for e in range(4)]
    if fill:
        end = bars * 4 * beat
        hits += [(end + 0.05, "tom"), (end + 0.45, "cymbal")]
    for t, d in hits:
        place(out, DRUMS[d](sr), t, sr)
    return out, sorted(hits)


CHORDS = {"Em": (52, 55, 59), "G": (55, 59, 62), "D": (50, 54, 57), "A": (57, 61, 64)}


def chord_progression(names: list[str], bpm: float = 120, sr: int = SR) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """One chord per 4/4 bar, restruck each beat."""
    beat = 60 / bpm
    out = np.zeros(int(len(names) * 4 * beat * sr))
    truth = []
    for i, name in enumerate(names):
        t0 = i * 4 * beat
        truth.append((t0, t0 + 4 * beat, name))
        for b in range(4):
            for p in CHORDS[name]:
                place(out, tone(p, beat * 0.98, 0.12, sr=sr), t0 + b * beat, sr)
    return out, truth


def note_sequence(notes: list[tuple[float, float, float]], sec: float, sr: int = SR, amp: float = 0.25) -> np.ndarray:
    out = np.zeros(int(sec * sr))
    for start, dur, pitch in notes:
        place(out, tone(pitch, dur, amp, sr=sr), start, sr)
    return out


def noise_burst(sec: float = 0.4, amp: float = 0.4, sr: int = SR, seed: int = 9) -> np.ndarray:
    n = int(sec * sr)
    return fade(amp * _noise(n, 1500, 6000, seed, sr), sr)


def reverb_tail(rt60: float, sr: int = SR, seed: int = 4) -> np.ndarray:
    """Dry burst then exponentially decaying noise with an exact RT60."""
    n = int((rt60 * 1.3 + 0.2) * sr)
    t = np.arange(n) / sr
    return 0.5 * np.random.default_rng(seed).standard_normal(n) / 4 * 10 ** (-3 * t / rt60)


def stereo(x: np.ndarray, width: float = 0.0, seed: int = 5) -> np.ndarray:
    if not width:
        return np.stack([x, x]).astype(np.float32)
    side = np.random.default_rng(seed).standard_normal(len(x)) * np.sqrt(np.mean(x**2)) * width
    return np.stack([x + side, x - side]).astype(np.float32)


@dataclass
class Song:
    audio: np.ndarray  # (2, n) float32
    stems: dict[str, np.ndarray]
    chords: list[tuple[float, float, str]]
    drums: list[tuple[float, str]]
    bpm: float
    sfx: tuple[float, float] | None


def song(bpm: float = 120, sfx_at: float | None = 9.3, sr: int = SR, repeats: int = 2) -> Song:
    names = ["Em", "G", "D", "A"] * repeats
    ch, truth = chord_progression(names, bpm, sr)
    dr, hits = drum_loop(bpm, len(names), sr)
    dr = dr[: len(ch)]
    beat = 60 / bpm
    bass = np.zeros_like(ch)
    for i, name in enumerate(names):
        for b in range(4):
            root = CHORDS[name][0]
            place(bass, tone(root - 12 if root < 55 else root - 24, beat * 0.9, 0.3, 4, sr), (i * 4 + b) * beat, sr)
    stems = {"drums": 0.6 * dr, "bass": bass, "other": ch}
    sfx = None
    if sfx_at is not None:
        fx = np.zeros_like(ch)
        place(fx, noise_burst(sr=sr), sfx_at, sr)
        stems["sfx"] = fx
        sfx = (sfx_at, sfx_at + 0.4)
    mix = sum(stems.values())
    return Song(stereo(np.asarray(mix) * 0.6), {k: stereo(v * 0.6) for k, v in stems.items()}, truth, hits, bpm, sfx)
