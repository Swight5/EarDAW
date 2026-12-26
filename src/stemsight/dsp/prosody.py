"""How something is said: loudness, pitch movement, rhythm, emphasis, and whether it is sung or spoken."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import theilslopes

from stemsight.audit.coverage import runs
from stemsight.schema import Measure, Prosody, RmsContour

from .onsets import resample

RATE = 16000
HOP_SEC = 0.01
CONTOUR_HOP = 0.05
FLOOR_DB = -90.0
Span = tuple[float, float]


def _measure(value: float | None, confidence: float) -> Measure:
    if value is None or not np.isfinite(value):
        return Measure()
    return Measure(value=round(float(value), 4), confidence=round(float(np.clip(confidence, 0, 1)), 3))


def _db(power: np.ndarray) -> np.ndarray:
    return np.maximum(10 * np.log10(power + 1e-12), FLOOR_DB)


def track_pitch(y: np.ndarray) -> np.ndarray:
    """MIDI pitch every 10 ms of 16 kHz audio, NaN where the voice is not clearly pitched."""
    if len(y) < 2048 or np.max(np.abs(y)) < 1e-3:
        return np.full(1 + len(y) // 160, np.nan)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=900, sr=RATE, frame_length=1024, hop_length=160)
    level = _db(uniform_filter1d(y.astype(np.float64) ** 2, 400)[:: 160])[: len(f0)]
    ok = voiced[: len(level)] & (level > max(-60.0, level.max() - 40))
    steady = np.zeros(len(f0), bool)
    for a, b in runs(ok):
        if b - a >= 8:  # shorter stretches are usually noise that happened to look periodic
            steady[a:b] = True
    return np.where(steady, 12 * np.log2(np.where(steady, f0, 440.0) / 440) + 69, np.nan)


def _syllable_rate(y: np.ndarray) -> Measure:
    if len(y) < 0.5 * RATE:
        return Measure()
    band = sosfiltfilt(butter(4, [300, 4000], "bandpass", fs=RATE, output="sos"), y)
    env = np.sqrt(np.maximum(sosfiltfilt(butter(2, 10, fs=RATE, output="sos"), band**2), 0))[::160]
    if env.max() < 1e-4:
        return Measure()
    peaks, _ = find_peaks(env / env.max(), prominence=0.12, distance=8)
    if len(peaks) < 3:
        return Measure()
    return _measure((len(peaks) - 1) / ((peaks[-1] - peaks[0]) * HOP_SEC), 0.3 + 0.07 * len(peaks))


def rms_contour(x: np.ndarray, sr: int) -> RmsContour:
    """25 ms level every 50 ms."""
    n, w = int(np.ceil(len(x) / sr / CONTOUR_HOP - 1e-9)), max(1, int(0.025 * sr))
    starts = [int(i * CONTOUR_HOP * sr) for i in range(n)]
    power = np.array([np.mean(x[s : s + w].astype(np.float64) ** 2) if s < len(x) else 0.0 for s in starts])
    return RmsContour(hop_sec=CONTOUR_HOP, values_dbfs=[round(float(v), 2) for v in _db(power)])


def measure_prosody(x: np.ndarray, sr: int, words: Sequence[Span] = ()) -> Prosody:
    """Prosody of one utterance of mono audio. `words` are (start, end) seconds within it."""
    out = Prosody(rms_contour=rms_contour(x, sr))
    if words:
        spoken = max(w[1] for w in words) - min(w[0] for w in words)
        out.speaking_rate_wpm = _measure(60 * len(words) / spoken if spoken > 0.2 else None, 0.3 + 0.1 * len(words))
    y = resample(x, sr, RATE)
    if len(y) < 2048:
        return out
    pitch = track_pitch(y)
    level = _db(uniform_filter1d(y.astype(np.float64) ** 2, 400)[::160])[: len(pitch)]
    active = level > max(-60.0, float(level.max()) - 35)
    v = np.flatnonzero(~np.isnan(pitch))
    if active.any():
        out.voiced_ratio = _measure(len(v) / max(1, int(active.sum())), 0.9) if level.max() > -60 else Measure()
        if out.voiced_ratio.value is not None:
            out.voiced_ratio.value = min(1.0, out.voiced_ratio.value)
    out.syllable_rate_hz = _syllable_rate(y)
    if len(v) >= 12:
        sure = min(1.0, len(v) / 40)
        some = v[np.linspace(0, len(v) - 1, min(len(v), 250)).astype(int)]
        out.pitch_median_hz = _measure(440 * 2 ** ((np.median(pitch[v]) - 69) / 12), sure)
        out.pitch_slope_st_per_sec = _measure(float(np.asarray(theilslopes(pitch[some], some * HOP_SEC)[0])), sure)
        out.pitch_range_st = _measure(np.percentile(pitch[v], 95) - np.percentile(pitch[v], 5), sure)
    return out


def voice_mode(x: np.ndarray, sr: int) -> tuple[Literal["spoken", "sung", "mixed", "unknown"], float]:
    """Singing holds pitches; speech keeps sliding between them."""
    pitch = track_pitch(resample(x, sr, RATE))
    voiced = runs(~np.isnan(pitch))
    total = sum(b - a for a, b in voiced)
    if total < 30:
        return "unknown", 0.0
    held = 0
    for a, b in voiced:
        if b - a >= 20:
            smooth = uniform_filter1d(pitch[a:b], 18, mode="nearest")  # averages out vibrato
            held += int(np.sum(np.abs(np.gradient(smooth, HOP_SEC)) < 4))
    longest = np.average([b - a for a, b in voiced], weights=[b - a for a, b in voiced]) * HOP_SEC
    score = 0.6 * held / total + 0.4 * min(1.0, float(longest) / 0.5)
    sure = round(float(min(1.0, abs(score - 0.5) * 2) * min(1.0, total / 100)), 3)
    return ("sung" if score > 0.62 else "spoken" if score < 0.45 else "mixed"), sure


def emphasis(x: np.ndarray, sr: int, words: Sequence[Span]) -> list[Measure]:
    """How much each word stands out from the others: sigmoid(0.4 energy + 0.3 pitch + 0.3 length), as z-scores."""
    if len(words) < 2:
        return [Measure() for _ in words]
    y = resample(x, sr, RATE)
    pitch = track_pitch(y)
    energy, height, length = np.zeros(len(words)), np.full(len(words), np.nan), np.zeros(len(words))
    for i, (a, b) in enumerate(words):
        seg = y[int(a * RATE) : max(int(a * RATE) + 1, int(b * RATE))]
        energy[i] = float(_db(np.array([np.mean(seg.astype(np.float64) ** 2) if len(seg) else 0.0]))[0])
        p = pitch[int(a / HOP_SEC) : int(b / HOP_SEC) + 1]
        p = p[~np.isnan(p)]
        height[i] = np.percentile(p, 80) if len(p) >= 3 else np.nan
        length[i] = b - a

    def z(v: np.ndarray) -> np.ndarray:
        known = ~np.isnan(v)
        spread = v[known].std() if known.sum() >= 2 else 0.0
        return np.where(known, (np.where(known, v, 0) - v[known].mean()) / spread, 0) if spread > 1e-6 else np.zeros(len(v))

    score = 0.4 * z(energy) + 0.3 * z(height) + 0.3 * z(length)
    sure = min(1.0, len(words) / 6) * (1.0 if np.mean(~np.isnan(height)) > 0.5 else 0.6)
    return [_measure(1 / (1 + np.exp(-s)), sure) for s in score]
