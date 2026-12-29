"""Effects as heard in the recording. A value is None when this audio gives no way to measure it.

These describe the sound, not the plug-ins behind it: a dry instrument that rings has an RT60 too.
"""

from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from stemsight.schema import EqBalance, FxProfile, Measure

from .loudness import crest_db, integrated_lufs, loudness_range, rms_dbfs
from .onsets import HOP_SEC, attack_time, flux, pick_peaks, pieces, resample

BANDS = {"sub": (20.0, 60.0), "low": (60.0, 250.0), "mid": (250.0, 4000.0), "high": (4000.0, np.inf)}


def _mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(0)


def _measure(value: float | None, confidence: float = 1.0) -> Measure:
    if value is None or not np.isfinite(value):
        return Measure()
    return Measure(value=round(float(value), 4), confidence=round(float(np.clip(confidence, 0, 1)), 3))


def _fit_decay(q: np.ndarray, lower: float, dt: float) -> tuple[float, float] | None:
    """(seconds per 60 dB, linearity) from a Schroeder curve between -5 dB and `lower` dB."""
    tail = 0.0
    result = None
    for _ in range(2):  # the second pass adds the energy cut off after the last frame
        s = np.cumsum(q[::-1])[::-1] + tail
        curve = 10 * np.log10(s / s[0] + 1e-30)
        k = np.flatnonzero((curve <= -5) & (curve >= lower))
        if len(k) < 5:
            return None
        slope, offset = np.polyfit(k * dt, curve[k], 1)
        if slope >= 0:
            return None
        spread = np.sum((curve[k] - curve[k].mean()) ** 2)
        linearity = 1 - np.sum((curve[k] - slope * k * dt - offset) ** 2) / spread
        t60 = -60 / slope
        tail = float(q[-5:].mean()) * t60 / (13.8 * dt)
        result = t60, float(linearity)
    return result


def _balanced_power(y: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Power per hop with octave bands weighted equally, so one loud tone cannot decide the result."""
    n = 2 ** int(np.ceil(np.log2(0.0232 * sr)))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    edges = 62.5 * 2.0 ** np.arange(0, np.log2(sr / 2 / 62.5))
    bands = np.zeros((len(edges), 1 + len(y) // hop), np.float32)
    for a, b, clip in pieces(y, n, hop):
        spec = np.abs(librosa.stft(clip, n_fft=n, hop_length=hop, center=False)) ** 2
        bands[:, a:b] = [spec[(freqs >= lo) & (freqs < 2 * lo)].sum(0) for lo in edges]
    peak = bands.max(1)
    usable = (peak > 1e-4 * peak.max()) & (peak > 10**3.5 * np.percentile(bands, 5, axis=1))
    return (bands[usable] / peak[usable, None]).mean(0) if usable.any() else bands.sum(0) / (peak.sum() + 1e-30)


def _until_it_rises(level: np.ndarray, i: int, by: float = 6.0) -> int:
    """The first frame after `i` that lies more than `by` dB above the lowest level since `i`."""
    size = 400
    while True:
        part = level[i : i + size]
        rises = np.flatnonzero(part > np.minimum.accumulate(part) + by)
        if len(rises):
            return i + int(rises[0])
        if i + size >= len(level):
            return len(level)
        size *= 4


def rt60(x: np.ndarray, sr: int) -> Measure:
    """Schroeder decay time of the fastest free decays: a room cannot ring longer than the driest sound in it."""
    y = _mono(x).astype(np.float32)
    if len(y) < 0.1 * sr or np.max(np.abs(y)) < 1e-6:
        return Measure()
    hop = round(0.005 * sr)
    p = _balanced_power(y, sr, hop)
    noise = float(np.percentile(p, 5))
    smooth = uniform_filter1d(p, 5, mode="nearest")
    level = 10 * np.log10(smooth + 1e-14)
    top = level.max()
    times, scores = [], []
    i = 0
    while i < len(p) - 8:
        near = level[max(0, i - 4) : i + 12]
        if level[i] < top - 40 or level[i] < near.max():
            i += 1
            continue
        j = _until_it_rises(level, i)
        quiet = np.flatnonzero(smooth[i:j] < 3 * noise)
        j = i + int(quiet[0]) if len(quiet) else j
        if j - i >= 8:
            depth = level[i] - level[i:j].min()
            lower = max(-25.0, 5 - depth)  # fit as much of the decay as the noise floor leaves visible
            fit = _fit_decay(np.maximum(p[i:j] - noise, 0), lower, hop / sr) if lower <= -15 else None
            if fit and fit[1] > 0.98 and 0.03 < fit[0] < 15:
                times.append(fit[0])
                scores.append(-lower / 25)
        i = max(j, i + 1)
    if not times:
        return Measure()
    t = np.array(times)
    value = float(np.percentile(t, 25))
    agreeing = np.abs(t / value - 1) < 0.25
    return _measure(value, np.mean(scores) * agreeing.mean() * min(1, 0.4 + 0.15 * agreeing.sum()))


def thd(x: np.ndarray, sr: int) -> Measure:
    """sqrt(sum A_k^2, k=2..10) / A_1 for a single steady pitch. Chords, noise and drums have none."""
    y = _mono(x).astype(np.float64)
    n = int(2 ** np.round(np.log2(0.37 * sr)))
    if len(y) < n or not np.any(y):
        return Measure()
    starts = np.linspace(0, len(y) - n, min(60, 1 + 2 * (len(y) - n) // n)).astype(int)
    frames = np.stack([y[s : s + n] for s in starts])
    energy = np.sum(frames**2, axis=1)
    frames = frames[energy > 1e-3 * energy.max()]
    power = np.abs(np.fft.rfft(frames * np.blackman(n), axis=1)) ** 2
    power[:, : int(20 * n / sr)] = 0

    def peak(row: np.ndarray, bin_: float) -> float:
        c = int(round(bin_))
        return float(row[max(0, c - 3) : c + 4].sum()) if c + 4 < len(row) else 0.0

    values = []
    for row in power:
        strongest = int(np.argmax(row))
        total = row.sum()
        for divisor in range(1, 6):
            c = int(round(strongest / divisor))
            if c < 8:
                break
            if c + 4 >= len(row):  # too close to the top to have a peak with two sides
                continue
            f0 = c - 3 + int(np.argmax(row[c - 3 : c + 4]))
            a, b, d = np.log(row[f0 - 1 : f0 + 2] + 1e-30)
            exact = f0 + 0.5 * (a - d) / (a - 2 * b + d) if a - 2 * b + d < 0 else f0
            e = np.array([peak(row, exact * k) for k in range(1, 11)])
            if e[0] > 1e-4 * e.max() and e.sum() > 0.98 * total:
                values.append(float(np.sqrt(e[1:].sum() / e[0])))
                break
    share = len(values) / len(frames)
    return _measure(float(np.median(values)), share) if len(values) >= 2 and share >= 0.3 else Measure()


def _spectrum(x: np.ndarray, sr: int, n: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Average power spectrum of (channels, frames) audio."""
    x = np.atleast_2d(x)
    if x.shape[1] < n:
        x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    last = x.shape[1] - n
    starts = [*range(0, last, n), last]  # the final window is moved back rather than zero-padded
    total = np.zeros(n // 2 + 1)
    for k in range(0, len(starts), 128):
        frames = np.concatenate([x[:, s : s + n] for s in starts[k : k + 128]]).astype(np.float64)
        total += np.sum(np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2, axis=0)
    return np.fft.rfftfreq(n, 1 / sr), total / (len(starts) * len(x))


def eq_balance(x: np.ndarray, sr: int) -> EqBalance:
    freqs, p = _spectrum(x, sr)
    shares = {k: float(p[(freqs >= lo) & (freqs < hi)].sum()) for k, (lo, hi) in BANDS.items()}
    total = sum(shares.values())
    if total <= 1e-12:
        return EqBalance(**{k: Measure() for k in BANDS})
    return EqBalance(**{k: Measure(value=v / total, confidence=1.0) for k, v in shares.items()})


def spectral_centroid(x: np.ndarray, sr: int) -> Measure:
    freqs, p = _spectrum(x, sr)
    m = np.sqrt(p)
    return _measure(float((freqs * m).sum() / m.sum())) if p.sum() > 1e-12 else Measure()


def width(x: np.ndarray) -> Measure:
    """Side energy over total: 0 is mono, 0.5 is unrelated channels, 1 is fully out of phase."""
    if x.ndim != 2 or x.shape[0] != 2:
        return Measure()
    left, right = x.astype(np.float64)
    mid, side = np.sum((left + right) ** 2), np.sum((left - right) ** 2)
    return _measure(side / (mid + side)) if mid + side > 0 else Measure()


def pan(x: np.ndarray) -> Measure:
    """-1 is hard left, 1 is hard right."""
    if x.ndim != 2 or x.shape[0] != 2:
        return Measure()
    left, right = np.sum(x.astype(np.float64) ** 2, axis=1)
    return _measure((right - left) / (right + left)) if left + right > 0 else Measure()


def transient_sharpness(x: np.ndarray, sr: int) -> Measure:
    """Median level rise, in dB, within 10 ms at each onset."""
    y = _mono(x).astype(np.float64)
    hop = max(1, sr // 1000)
    if len(y) < 50 * hop or not np.any(y):
        return Measure()
    p = uniform_filter1d(np.add.reduceat(y**2, np.arange(0, len(y), hop)) / hop, 4, mode="constant")
    rises, loudest, around = [], p.max(), np.pad(p, 15)
    for f in pick_peaks(flux(resample(y, sr))):
        t = attack_time(y, sr, f * HOP_SEC)
        c = int((f * HOP_SEC if t is None else t) * 1000)
        local = p[max(0, c - 20) : c + 300]  # long enough to see where a slow swell is heading
        if not len(local) or local.max() < 1e-4 * loudest:
            continue
        level = 10 * np.log10(around[c : c + 30] + 1e-4 * local.max())  # from 15 ms before the attack
        rises.append(max(level[15 + s + 5] - level[15 + s - 5] for s in range(-6, 7) if 20 + s < len(level)))
    return _measure(float(np.median(rises)), min(1.0, 0.3 + 0.1 * len(rises))) if rises else Measure()


def fx_profile(x: np.ndarray, sr: int) -> FxProfile:
    """All measurements for one track, given (channels, frames)."""
    return FxProfile(
        integrated_lufs=_measure(integrated_lufs(x, sr)),
        rms_dbfs=_measure(rms_dbfs(x)),
        crest_db=_measure(crest_db(x)),
        loudness_range_lu=_measure(loudness_range(x, sr)),
        rt60_sec=rt60(x, sr),
        thd_ratio=thd(x, sr),
        spectral_centroid_hz=spectral_centroid(x, sr),
        transient_sharpness=transient_sharpness(x, sr),
        eq_balance=eq_balance(x, sr),
        stereo_width=width(x),
        stereo_pan=pan(x),
    )
