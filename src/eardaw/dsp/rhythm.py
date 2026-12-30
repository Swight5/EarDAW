"""Beats, bars and tempo. Audio with no steady pulse has no grid, rather than an invented one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from .grid import BeatGrid
from .onsets import HOP_SEC, RATE, attack_time, flux, resample

MIN_BPM, MAX_BPM = 45.0, 215.0
MIN_PULSE = 0.12
ROUNDING_SEC = 0.025  # a beat counted back to this much before the file is the first beat of the file
LOW_BAND = butter(4, 150, "lowpass", fs=RATE, output="sos")


@dataclass
class BeatTrack:
    beats: np.ndarray  # seconds
    downbeats: np.ndarray  # seconds
    confidence: float
    filled: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # indices of beats nobody heard, only counted


def _autocorrelation(env: np.ndarray, max_lag: int) -> np.ndarray:
    e = env - env.mean()
    n = len(e)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(e, size)
    ac = np.fft.irfft(f * np.conj(f), size)[: max_lag + 1]
    ac = ac / np.maximum(n - np.arange(max_lag + 1), 1)
    return ac / ac[0] if ac[0] > 0 else np.zeros(max_lag + 1)


def _tempo(env: np.ndarray) -> tuple[float, float]:
    """Beat period in frames and pulse strength from 0 to 1."""
    lo, hi = int(60 / MAX_BPM / HOP_SEC), int(np.ceil(60 / MIN_BPM / HOP_SEC))
    top = min(4 * hi + 4, len(env) - 1)
    ac = _autocorrelation(env, top)
    smooth = np.maximum.reduce([ac, np.roll(ac, 1), np.roll(ac, -1)])  # tolerate 5 ms of jitter
    lags = np.arange(lo, hi + 1)
    comb = np.zeros(len(lags))
    count = np.zeros(len(lags))
    for k in range(1, 5):
        ok = lags * k <= top
        comb[ok] += smooth[lags[ok] * k]
        count[ok] += 1
    comb /= np.maximum(count, 1)
    prior = np.exp(-0.5 * (np.log2(60 / (lags * HOP_SEC) / 120) / 0.9) ** 2)
    best = int(np.argmax(np.maximum(comb, 0) * prior))
    return float(lags[best]), float(comb[best])


def _dp_beats(env: np.ndarray, period: float, tightness: float = 120.0) -> np.ndarray:
    """Ellis (2007): the beat sequence that best balances strong onsets against even spacing."""
    e = env / (env.std() + 1e-12)
    lags = np.arange(max(1, int(period * 0.5)), int(period * 2) + 1)
    cost = -tightness * np.log(lags / period) ** 2
    score, back = e.copy(), np.full(len(e), -1)
    for i in range(lags[0], len(e)):
        k = lags[: np.searchsorted(lags, i, "right")]
        c = score[i - k] + cost[: len(k)]
        j = int(np.argmax(c))
        if c[j] > 0:
            score[i] += c[j]
            back[i] = i - k[j]
    tail = int(len(e) - period)
    i = max(0, tail) + int(np.argmax(score[max(0, tail) :]))
    out = []
    while i >= 0:
        out.append(i)
        i = back[i]
    return np.array(out[::-1])


def _strength(env: np.ndarray, frames: np.ndarray, reach: int = 6) -> np.ndarray:
    return np.array([env[max(0, int(f) - reach) : int(f) + reach + 1].max(initial=0.0) for f in frames])


def _fix_octave(env: np.ndarray, period: float) -> tuple[float, np.ndarray]:
    """Halve a tempo whose alternate beats are empty; double one whose midpoints are as strong as its beats."""
    beats = _dp_beats(env, period)
    for _ in range(2):
        if len(beats) < 6:
            break
        s = _strength(env, beats)
        even, odd = np.median(s[::2]), np.median(s[1::2])
        mid = np.median(_strength(env, (beats[1:] + beats[:-1]) / 2))
        if min(even, odd) < 0.2 * max(even, odd) and period * 2 * HOP_SEC <= 60 / MIN_BPM:
            period *= 2
        elif mid > 0.75 * np.median(s) and 60 / (period / 2 * HOP_SEC) <= 185:
            period /= 2
        else:
            break
        beats = _dp_beats(env, period)
    return period, beats


def _zscore(x: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """Standard scores, or zeros when the values barely differ and would only amplify noise."""
    return (x - x.mean()) / x.std() if x.std() > floor else np.zeros_like(x)


def _levels(y: np.ndarray, beats: np.ndarray, sec: float) -> np.ndarray:
    """RMS just after each beat."""
    n = int(sec * RATE)
    return np.array([np.sqrt(np.mean(y[i : i + n] ** 2)) if i < len(y) else 0.0 for i in (beats * RATE).astype(int)])


def _beat_chroma(y: np.ndarray, beats: np.ndarray, win: int = 4096, hop: int = 512) -> np.ndarray:
    """Unit pitch-class profile per beat, from windows that fit inside the beat so neighbours do not leak in."""
    chroma = librosa.feature.chroma_stft(y=y, sr=RATE, n_fft=win, hop_length=hop, tuning=0.0, norm=None)
    centre = np.arange(chroma.shape[1]) * hop / RATE
    half = win / 2 / RATE
    ends = np.append(beats[1:], beats[-1] + np.median(np.diff(beats)))
    out = np.zeros((len(beats), 12))
    for i, (a, b) in enumerate(zip(beats, ends, strict=True)):
        inside = (centre - half >= a - 0.01) & (centre + half <= b + 0.005)
        if not inside.any():
            inside = np.arange(len(centre)) == np.argmin(np.abs(centre - (a + b) / 2))
        out[i] = chroma[:, inside].sum(1)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def _downbeats(y: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Bars start where accents, low notes and harmony changes line up. Chooses between 3 and 4 beats."""
    accent = _levels(y, beats, 0.05)  # level, not flux: flux is log-compressed and hides accents
    loudest = accent.max() + 1e-12
    low = _levels(np.asarray(sosfilt(LOW_BAND, y)), beats, 0.1) / loudest
    accent = accent / loudest
    change = np.concatenate([[0], 1 - np.sum((c := _beat_chroma(y, beats))[1:] * c[:-1], axis=1)])
    change[~np.any(c, axis=1)] = 0  # a silent beat is not a harmony change
    salience = 0.4 * _zscore(accent) + 0.3 * _zscore(low) + (0.6 * _zscore(change) if change.max() > 0.08 else 0)
    best, choice = -np.inf, (4, 0)
    for m in (4, 3):
        for p in range(m):
            on = np.zeros(len(beats), bool)
            on[p::m] = True
            if on.all() or not on.any():
                continue
            score = salience[on].mean() - salience[~on].mean() + (0.1 if m == 4 else 0)
            if score > best + 1e-9:
                best, choice = score, (m, p)
    return beats[choice[1] :: choice[0]]


def _refine(y: np.ndarray, beats: np.ndarray, reach: float = 0.035) -> np.ndarray:
    return np.array([t if (a := attack_time(y, RATE, t, reach, reach)) is None else a for t in beats])


def track_beats_dsp(x: np.ndarray, sr: int) -> BeatTrack | None:
    y = resample(x, sr)
    if len(y) < 2 * RATE:
        return None
    env = flux(y)
    if env.max() <= 0:
        return None
    period, strength = _tempo(env)
    if strength < MIN_PULSE:
        return None
    _, frames = _fix_octave(env, period)
    s = _strength(env, frames)
    live = np.flatnonzero(s > 0.1 * np.median(s))  # drop beats laid over leading or trailing silence
    if len(live) < 4:
        return None
    beats = _refine(y, frames[live[0] : live[-1] + 1] * HOP_SEC)
    beats = beats[np.concatenate([[True], np.diff(beats) > 0.1])]
    return BeatTrack(beats, _downbeats(y, beats), float(np.clip(strength, 0, 1)))


def _beat_lengths(marks: np.ndarray) -> np.ndarray:
    """Length of a beat at every gap between marks. Where the marks are too uneven to tell, the nearest steady part counts."""
    gaps = np.diff(marks)
    typical = float(np.median(gaps))
    length = np.full(len(gaps), np.nan)
    for i in range(len(gaps)):
        near = gaps[max(0, i - 7) : i + 8]
        middle = float(np.median(near))
        if np.mean(np.abs(near / middle - 1) < 0.12) >= 0.6:
            octave = np.log2(middle / typical)
            length[i] = middle / 2 ** round(octave) if abs(octave - round(octave)) < 0.2 else middle  # double time is not a new tempo
    known = np.flatnonzero(~np.isnan(length))
    if not len(known):
        return np.full(len(gaps), typical)
    return length[known[_nearest(known, np.arange(len(gaps)))]]


def regular_beats(marks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The steady pulse in the beats a network marked one by one, and which of these beats had to be filled in.

    Picks the chain of marks whose spacing stays closest to whole numbers of beats. Stray marks and the extra ones of a passage
    in double time drop out, while the tempo may still drift or change.
    """
    n = len(marks)
    if n < 4:
        return marks, np.zeros(n, bool)
    length = np.pad(_beat_lengths(marks), 1, "edge")  # length[i] is before mark i, length[i + 1] after it
    score, back = np.ones(n), np.full(n, -1)
    for j in range(1, n):
        i = np.arange(max(0, j - 40), j)
        gap = marks[j] - marks[i]
        beat = np.stack([length[i], length[i + 1], np.full(len(i), length[j]), np.full(len(i), length[j + 1])])
        count = np.maximum(1, np.round(gap / beat))
        off = 15 * np.log(gap / (count * beat)) ** 2 + 0.3 * (count - 1)
        total = score[i] - np.minimum(off.min(0), 6)  # a limit, so that one break never costs the whole part before it
        best = int(np.argmax(total))
        if total[best] > 0:
            score[j] += total[best]
            back[j] = i[best]
    chain = [int(np.argmax(score))]
    while back[chain[-1]] >= 0:
        chain.append(int(back[chain[-1]]))
    beats, filled = [marks[chain[-1]]], [False]
    for i, j in zip(chain[:0:-1], chain[-2::-1], strict=True):
        gap = marks[j] - marks[i]
        count = min((max(1, round(gap / b)) for b in (length[i], length[i + 1], length[j], length[j + 1])), key=lambda c: abs(np.log(gap / (c * length[i + 1]))))
        beats += [marks[i] + gap * k / count for k in range(1, count)] + [marks[j]]
        filled += [True] * (count - 1) + [False]
    return np.array(beats), np.array(filled)


def beat_network(checkpoint: str, device: str = "cpu") -> Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]:
    from beat_this.inference import Audio2Beats  # pyright: ignore[reportMissingImports]

    return Audio2Beats(checkpoint_path=checkpoint, device=device, dbn=False)


def track_beats_neural(x: np.ndarray, sr: int, network: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]) -> BeatTrack | None:
    """beat_this (Foscarin et al., 2024). Its 20 ms steps are sharpened to the real attacks."""
    y = resample(x, sr)
    if len(y) < 2 * RATE or not np.any(y):
        return None
    beats, downs = network(y, RATE)
    beats, downs = np.asarray(beats, float), np.asarray(downs, float)
    if len(beats) < 4:
        return None
    env = flux(y)
    s = _strength(env, beats / HOP_SEC)
    gaps = np.diff(beats)
    steady = float(np.mean(np.abs(gaps / np.median(gaps) - 1) < 0.15))
    evident = float(np.mean(s > np.median(env) + 0.1 * env.max()))
    if steady < 0.5 or evident < 0.4:
        return None
    beats, filled = regular_beats(beats)
    refined = _refine(y, beats)
    if len(downs):
        away = np.abs(beats[:, None] - downs[None])
        downs = refined[np.unique(away.argmin(0)[away.min(0) < 0.25 * np.median(np.diff(beats))])]
    return BeatTrack(refined, downs, 0.5 * steady + 0.5 * evident, np.flatnonzero(filled))


def _nearest(points: np.ndarray, x: np.ndarray) -> np.ndarray:
    """For each value of `x`, the index of the nearest of the ascending `points`. The earlier one wins a tie."""
    right = np.clip(np.searchsorted(points, x), 1, max(1, len(points) - 1))
    left = right - 1
    return np.where(np.abs(x - points[left]) <= np.abs(points[np.minimum(right, len(points) - 1)] - x), left, np.minimum(right, len(points) - 1))


def _local_periods(beats: np.ndarray, reach: int = 4) -> np.ndarray:
    """Beat length around each beat from a straight-line fit over its neighbours."""

    def slope(y: np.ndarray) -> np.ndarray:
        k = np.arange(y.shape[-1]) - (y.shape[-1] - 1) / 2
        return (y - y.mean(-1, keepdims=True)) @ k / (k @ k)

    n, width = len(beats), 2 * reach + 1
    out = np.empty(n)
    if n >= width:
        out[reach : n - reach] = slope(np.lib.stride_tricks.sliding_window_view(beats, width))
    for i in range(n):
        if not reach <= i < n - reach or n < width:
            out[i] = slope(beats[max(0, i - reach) : min(n, i + reach + 1)])
    return out


def _number_beats(is_down: np.ndarray, meter: int, reset_cost: float = 2.5) -> tuple[np.ndarray, float]:
    """Best 0-based position in the bar for each beat. Starting a bar early costs more than one stray vote."""
    down = is_down.tolist()
    score = [1.0 if down[0] else -1.0] + [-1.0 if down[0] else 0.0] * (meter - 1)
    bar_from = [0] * len(down)  # where the beat before this one stood, if this one starts a bar
    for i in range(1, len(down)):
        first, bar_from[i] = score[-1], meter - 1
        best = max(score[:-1])
        if best - reset_cost > first:
            first, bar_from[i] = best - reset_cost, score.index(best)
        other = -1.0 if down[i] else 0.0
        score = [first + (1.0 if down[i] else -1.0), *(v + other for v in score[:-1])]
    total = max(score)
    state = score.index(total)
    path = np.empty(len(down), int)
    for i in range(len(down) - 1, -1, -1):
        path[i] = state
        state = state - 1 if state else bar_from[i]
    return path, total


def build_grid(track: BeatTrack, n_samples: int, sr: int) -> BeatGrid:
    beats, duration = np.asarray(track.beats, float), n_samples / sr
    period = _local_periods(beats)
    near = 0.3 * np.median(period)
    downs = np.sort(track.downbeats)
    is_down = np.abs(downs[_nearest(downs, beats)] - beats) < near if len(downs) else np.zeros(len(beats), bool)
    options = {m: _number_beats(is_down, m) for m in (4, 3, 2, 5, 6, 7)}
    meter = max(options, key=lambda m: options[m][1] + (0.5 if m == 4 else 0))
    pos = options[meter][0]
    starts = pos == 0
    agree = float(np.sum(starts & is_down) / max(1, np.sum(starts | is_down)))

    before = np.arange(1, int((beats[0] + ROUNDING_SEC) / period[0]) + 1)[::-1]
    after = np.arange(1, max(0, int(np.ceil((duration - beats[-1]) / period[-1] - 1e-6) - 1)) + 1)
    t = np.concatenate([beats[0] - before * period[0], beats, beats[-1] + after * period[-1]])
    t = np.maximum(t, 0.0)
    pos = np.concatenate([(pos[0] - before) % meter, pos, (pos[-1] + after) % meter])
    local = np.concatenate([np.full(len(before), period[0]), period, np.full(len(after), period[-1])])
    conf = np.full(len(t), track.confidence)
    conf[len(before) + track.filled] *= 0.25
    conf[: len(before)] *= 0.25
    conf[len(t) - len(after) :] *= 0.25 if len(after) else 1
    return BeatGrid(
        beats=t,
        bar_numbers=np.cumsum(pos == 0),
        beat_numbers=pos + 1,
        local_bpm=60 / local,
        confidence=np.clip(conf, 0, 1),
        bpm=round(float(np.median(60 / period)), 3),
        bpm_confidence=round(float(np.clip(track.confidence, 0, 1)), 3),
        numerator=meter,
        meter_confidence=round(agree * float(np.clip(track.confidence, 0, 1)), 3),
        sample_rate=sr,
    )
