"""Beats, bars and tempo. Audio with no steady pulse has no grid, rather than an invented one."""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from stemsight.schema import Beat, Position, Scene, TimeSignature

from .onsets import HOP_SEC, RATE, attack_time, flux, resample

MIN_BPM, MAX_BPM = 45.0, 215.0
MIN_PULSE = 0.12
LOW_BAND = butter(4, 150, "lowpass", fs=RATE, output="sos")


@dataclass
class BeatTrack:
    beats: np.ndarray  # seconds
    downbeats: np.ndarray  # seconds
    confidence: float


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


def track_beats_neural(x: np.ndarray, sr: int, checkpoint: str, device: str = "cpu") -> BeatTrack | None:
    """beat_this (Foscarin et al., 2024). Its 20 ms steps are sharpened to the real attacks."""
    from beat_this.inference import Audio2Beats

    y = resample(x, sr)
    if len(y) < 2 * RATE or not np.any(y):
        return None
    beats, downs = Audio2Beats(checkpoint_path=checkpoint, device=device, dbn=False)(y, RATE)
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
    refined = _refine(y, beats)
    downs = refined[np.unique(np.argmin(np.abs(beats[:, None] - downs[None]), axis=0))] if len(downs) else downs
    return BeatTrack(refined, downs, 0.5 * steady + 0.5 * evident)


@dataclass
class BeatGrid:
    """Every beat inside the file, numbered by bar."""

    beats: np.ndarray  # seconds
    bar_numbers: np.ndarray
    beat_numbers: np.ndarray
    local_bpm: np.ndarray
    confidence: np.ndarray
    bpm: float
    bpm_confidence: float
    numerator: int
    meter_confidence: float
    sample_rate: int
    _edges: tuple[np.ndarray, np.ndarray, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        first, last = 60 / self.local_bpm[0], 60 / self.local_bpm[-1]
        t = np.concatenate([[self.beats[0] - first], self.beats, [self.beats[-1] + last, self.beats[-1] + 2 * last]])
        beat, bar = list(self.beat_numbers), list(self.bar_numbers)
        for _ in range(2):
            wrap = beat[-1] >= self.numerator
            beat.append(1 if wrap else beat[-1] + 1)
            bar.append(bar[-1] + wrap)
        starts_bar = beat[0] == 1
        beat.insert(0, self.numerator if starts_bar else beat[0] - 1)
        bar.insert(0, max(0, bar[0] - starts_bar))
        self._edges = (t, np.array(bar), np.array(beat))

    def position(self, sample: int) -> Position:
        t, bars, numbers = self._edges
        sec = sample / self.sample_rate
        i = int(np.clip(np.searchsorted(t, sec, "right") - 1, 0, len(t) - 2))
        width = t[i + 1] - t[i]
        q = round((sec - t[i]) / width * 4) / 4
        grid_time = t[i] + q * width
        if q >= 1:
            i, q = i + 1, q - 1
        return Position(bar=int(bars[i]), beat=float(numbers[i] + q), grid_offset_ms=round((sec - grid_time) * 1000, 3))

    def off_grid(self, sec: float) -> float:
        """Seconds to the nearest quarter or third of a beat, which covers straight, swung and triplet playing."""
        t, _, _ = self._edges
        i = int(np.clip(np.searchsorted(t, sec, "right") - 1, 0, len(t) - 2))
        width = t[i + 1] - t[i]
        phase = (sec - t[i]) / width
        return float(min(abs(phase - round(phase * k) / k) for k in (4, 3)) * width)

    def bar_of(self, sample: int) -> int:
        t, bars, _ = self._edges
        return int(bars[int(np.clip(np.searchsorted(t, sample / self.sample_rate + 1e-4, "right") - 1, 0, len(t) - 1))])

    def bar_span(self, first: int, last: int) -> tuple[float, float] | None:
        """Seconds from the start of bar `first` to the end of bar `last`."""
        t, bars, _ = self._edges
        inside = np.flatnonzero((bars >= first) & (bars <= last))
        if not len(inside):
            return None
        end = t[inside[-1] + 1] if inside[-1] + 1 < len(t) else t[-1]
        return max(0.0, float(t[inside[0]])), float(end)

    @property
    def time_signature(self) -> TimeSignature:
        return TimeSignature(numerator=self.numerator, denominator=4, confidence=self.meter_confidence)

    def to_schema(self) -> list[Beat]:
        rows = zip(self.beats, self.bar_numbers, self.beat_numbers, self.local_bpm, self.confidence, strict=True)
        return [
            Beat(sample=int(round(t * self.sample_rate)), bar=int(b), beat=int(n), local_bpm=round(float(v), 3), confidence=round(float(c), 3))
            for t, b, n, v, c in rows
        ]


def grid_of(scene: Scene) -> BeatGrid | None:
    """The beat grid of a saved scene, or None when it has no beats."""
    rows, meta = scene.beat_grid, scene.meta
    if not rows or meta.bpm is None or meta.time_signature is None:
        return None
    return BeatGrid(
        beats=np.array([b.sample for b in rows]) / meta.sample_rate,
        bar_numbers=np.array([b.bar for b in rows]),
        beat_numbers=np.array([b.beat for b in rows]),
        local_bpm=np.array([b.local_bpm for b in rows]),
        confidence=np.array([b.confidence for b in rows]),
        bpm=meta.bpm,
        bpm_confidence=meta.bpm_confidence,
        numerator=meta.time_signature.numerator,
        meter_confidence=meta.time_signature.confidence,
        sample_rate=meta.sample_rate,
    )


def _local_periods(beats: np.ndarray, reach: int = 4) -> np.ndarray:
    """Beat length around each beat from a straight-line fit over its neighbours."""
    n = len(beats)
    out = np.empty(n)
    for i in range(n):
        a, b = max(0, i - reach), min(n, i + reach + 1)
        k = np.arange(a, b) - (a + b - 1) / 2
        out[i] = (k @ (beats[a:b] - beats[a:b].mean())) / (k @ k)
    return out


def _number_beats(is_down: np.ndarray, meter: int, reset_cost: float = 2.5) -> tuple[np.ndarray, float]:
    """Best 0-based position in the bar for each beat. Starting a bar early costs more than one stray vote."""
    n = len(is_down)
    emit = np.zeros((n, meter))
    emit[:, 0] = np.where(is_down, 1.0, -1.0)
    emit[is_down, 1:] = -1.0
    score, back = emit[0].copy(), np.zeros((n, meter), int)
    for i in range(1, n):
        prev = np.roll(score, 1)
        back[i] = np.roll(np.arange(meter), 1)
        j = int(np.argmax(score[:-1])) if meter > 1 else 0
        if score[j] - reset_cost > prev[0]:
            prev[0], back[i, 0] = score[j] - reset_cost, j
        score = prev + emit[i]
    state = int(np.argmax(score))
    total = float(score[state])
    path = np.empty(n, int)
    for i in range(n - 1, -1, -1):
        path[i] = state
        state = back[i, state]
    return path, total


def build_grid(track: BeatTrack, n_samples: int, sr: int) -> BeatGrid:
    beats, duration = np.asarray(track.beats, float), n_samples / sr
    period = _local_periods(beats)
    near = 0.3 * np.median(period)
    is_down = np.array([bool(len(track.downbeats)) and np.min(np.abs(track.downbeats - b)) < near for b in beats])
    options = {m: _number_beats(is_down, m) for m in (4, 3, 2, 5, 6, 7)}
    meter = max(options, key=lambda m: options[m][1] + (0.5 if m == 4 else 0))
    pos = options[meter][0]
    starts = pos == 0
    agree = float(np.sum(starts & is_down) / max(1, np.sum(starts | is_down)))

    before = np.arange(1, int(beats[0] / period[0] + 1e-6) + 1)[::-1]
    after = np.arange(1, max(0, int(np.ceil((duration - beats[-1]) / period[-1] - 1e-6) - 1)) + 1)
    t = np.concatenate([beats[0] - before * period[0], beats, beats[-1] + after * period[-1]])
    t = np.maximum(t, 0.0)
    pos = np.concatenate([(pos[0] - before) % meter, pos, (pos[-1] + after) % meter])
    local = np.concatenate([np.full(len(before), period[0]), period, np.full(len(after), period[-1])])
    conf = np.full(len(t), track.confidence)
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
