"""A simple formant voice with exactly known pitch, pitch slope and syllable rate. Not real speech."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

VOWELS = {"a": (730, 1090, 2440), "e": (530, 1840, 2480), "i": (270, 2290, 3010), "o": (570, 840, 2410), "u": (300, 870, 2240)}


def _resonate(x: np.ndarray, hz: float, width: float, sr: int) -> np.ndarray:
    r = np.exp(-np.pi * width / sr)
    a = [1, -2 * r * np.cos(2 * np.pi * hz / sr), r * r]
    return lfilter([sum(a)], a, x)


def vowel(semitones: np.ndarray, name: str = "a", sr: int = 44100, breath: float = 0.003, seed: int = 0) -> np.ndarray:
    """Voice following a pitch curve given in MIDI semitones per sample."""
    phase = np.cumsum(440 * 2 ** ((semitones - 69) / 12)) / sr
    pulse = np.diff(np.floor(phase), prepend=0) + breath * np.random.default_rng(seed).standard_normal(len(phase))
    x = lfilter([1], [1, -0.95], pulse)
    out = sum(g * _resonate(x, f, w, sr) for f, w, g in zip(VOWELS[name], (80, 100, 120), (1.0, 0.6, 0.3), strict=True))
    return 0.25 * out / np.max(np.abs(out))


def glide(sec: float, start_st: float, slope: float, sr: int = 44100, name: str = "a") -> np.ndarray:
    """One steady-loudness vowel whose pitch moves by `slope` semitones per second."""
    return vowel(start_st + slope * np.arange(int(sec * sr)) / sr, name, sr)


def syllables(rate: float, sec: float, pitch: float = 50, sr: int = 44100, wobble: float = 1.5) -> np.ndarray:
    """Vowels pulsing at `rate` per second with drifting pitch, like speech rhythm."""
    t = np.arange(int(sec * sr)) / sr
    x = vowel(pitch + wobble * np.sin(2 * np.pi * 0.7 * t) + 2.5 * np.sin(2 * np.pi * rate * t + 1), "a", sr)
    return x * np.clip(np.sin(np.pi * rate * t) ** 2 * 1.3 - 0.15, 0.0, 1)


def sung(pitches: list[float], sec_each: float, sr: int = 44100) -> np.ndarray:
    """Held notes with gentle vibrato."""
    t = np.arange(int(sec_each * sr)) / sr
    env = np.minimum(1, np.minimum(t, t[::-1]) / 0.03)
    return np.concatenate([env * vowel(p + 0.25 * np.sin(2 * np.pi * 5.5 * t), "o", sr, seed=i) for i, p in enumerate(pitches)])
