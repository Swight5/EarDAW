"""The checks. Each takes a `Subject` and returns findings, or raises `Skip` with the reason it cannot judge."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import soxr
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey
from scipy.stats import theilslopes

from stemsight.audit.coverage import frame_power, runs
from stemsight.dsp.loudness import db, true_peaks
from stemsight.schema import Finding, Scene, Severity, Track

Span = tuple[float, float]  # seconds
MOST = 8  # findings per check; the closest ones are joined until this many are left
AUDIBLE = 1e-6  # -60 dBFS


class Skip(Exception):
    """The check cannot say anything about this recording."""


@dataclass(frozen=True)
class Limits:
    """A check reports a finding when its measurement passes the limit."""

    flat_samples: int = 3
    true_peak_dbtp: float = -1.0
    masking: float = 0.5  # 0 = no shared energy, 1 = the same spectrum
    hum_db: float = 12.0
    correlation: float = 0.0
    tempo_drift_pct: float = 2.0
    vocals_db: float = -6.0


@dataclass
class Subject:
    scene: Scene
    mix: np.ndarray  # (channels, frames)
    stems: Mapping[str, np.ndarray]
    limits: Limits

    @property
    def sr(self) -> int:
        return self.scene.meta.sample_rate

    @property
    def seconds(self) -> float:
        return self.mix.shape[1] / self.sr

    def tracks(self, role: str) -> list[Track]:
        """Tracks with this role that have sound of their own."""
        return [t for t in self.scene.tracks if t.role == role and t.name in self.stems]

    def sound(self, tracks: Sequence[Track]) -> np.ndarray:
        return np.sum([self.stems[t.name] for t in tracks], axis=0, dtype=np.float64)

    def cut(self, x: np.ndarray, span: Span) -> np.ndarray:
        return x[:, max(0, int(span[0] * self.sr)) : int(span[1] * self.sr)]

    @cached_property
    def _bars(self) -> tuple[np.ndarray, np.ndarray]:
        grid = self.scene.beat_grid
        return np.array([b.sample for b in grid]), np.array([b.bar for b in grid])

    def bar(self, sec: float) -> int | None:
        at, bars = self._bars
        return int(bars[max(0, int(np.searchsorted(at, sec * self.sr + 1, "right")) - 1)]) if len(at) else None

    def finding(self, check: Any, span: Span, severity: Severity, confidence: float, tracks: Sequence[Track] = (), **what: Any) -> Finding:
        start, end = max(0.0, span[0]), min(self.seconds, span[1])
        names = [t.name for t in tracks]
        key = "|".join([check, str(round(start * self.sr)), *names])
        what["measured"] = round(float(what["measured"]), 3)
        return Finding(
            id="cr_" + hashlib.sha256(key.encode()).hexdigest()[:12],
            check=check,
            severity=severity,
            confidence=round(confidence, 2),
            tracks=names,
            start_sec=round(start, 3),
            end_sec=round(end, 3),
            bar_start=self.bar(start),
            bar_end=self.bar(max(start, end - 0.05)),
            **what,
        )


def _join(spans: Sequence[Span], gap: float) -> list[Span]:
    """Join spans less than `gap` seconds apart, then the closest others until no more than MOST remain."""
    out: list[Span] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    while len(out) > MOST:
        i = min(range(len(out) - 1), key=lambda i: out[i + 1][0] - out[i][1])
        out[i : i + 2] = [(out[i][0], out[i + 1][1])]
    return out


def _trust(tracks: Sequence[Track]) -> float:
    """What rests on separated stems is only as good as the separation."""
    methods = {t.stem_method for t in tracks}
    return 0.95 if methods <= {"exact"} else 0.7 if methods <= {"exact", "neural"} else 0.4


def _caveat(tracks: Sequence[Track]) -> str:
    return " (a rough estimate, because these stems come from the fast separation)" if _trust(tracks) < 0.5 else ""


# -- clipping ------------------------------------------------------------------------------------------

LSB = 1.01 / 32768  # samples this close count as equal, which allows for 16-bit files
CORNER = 8 * LSB  # clipping cuts a slope off sharply, while a natural peak levels out first
QUIETEST_CEILING = 0.02


def _flat_tops(x: np.ndarray, least: int, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(first sample, length, level) of every stretch where one channel is cut off at a ceiling."""
    step = np.abs(np.diff(x.astype(np.float64)))
    flat = np.concatenate([[False], step <= LSB, [False]])
    edge = np.flatnonzero(flat[1:] != flat[:-1])
    first, last = edge[::2], edge[1::2]  # samples first..last are equal
    inside = (last - first + 1 >= least) & (first > 0) & (last < len(x) - 1)
    first, last = first[inside], last[inside]
    level = x[first].astype(np.float64)
    sharp = (step[first - 1] > CORNER) & (step[last] > CORNER) & (np.abs(level) > QUIETEST_CEILING)
    first, last, level = first[sharp], last[sharp], level[sharp]
    if not len(first):
        return first, last, level

    block = max(1, sr // 20)
    starts = np.arange(0, len(x), block)
    high, low = (np.pad(f.reduceat(x, starts), 1, "edge") for f in (np.maximum, np.minimum))
    high, low = np.max([high[:-2], high[1:-1], high[2:]], axis=0), np.min([low[:-2], low[1:-1], low[2:]], axis=0)
    at = first // block
    topmost = np.where(level > 0, level >= high[at] - LSB, level <= low[at] + LSB)
    return first[topmost], (last - first + 1)[topmost], level[topmost]


def clipping(s: Subject) -> list[Finding]:
    tops = [_flat_tops(x, s.limits.flat_samples, s.sr) for x in s.mix]
    first, length, level = (np.concatenate([t[i] for t in tops]) for i in range(3))
    out = []
    for a, b in _join([(i / s.sr, (i + n) / s.sr) for i, n in zip(first, length, strict=True)], 1.0):
        here = (first >= a * s.sr - 1) & (first <= b * s.sr)
        count, longest, ceiling = int(here.sum()), int(length[here].max()), 2 * db(float(np.abs(level[here]).max()))
        if count < 2 and longest < 2 * s.limits.flat_samples:
            continue  # one flat top can be chance, and nobody would hear it
        out.append(
            s.finding(
                "clipping", (a, b), "error" if count >= 10 else "warning", 0.95 if ceiling > -1 else 0.8,
                measured=longest, threshold=s.limits.flat_samples, unit="samples",
                summary=f"{count} peaks are cut off flat at {ceiling:.1f} dBFS, for up to {longest} samples",
                suggestion="Lower the recording or limiter level and render again. A declipper can only soften what is already cut off.",
            )
        )  # fmt: skip
    return out


# -- true peak -----------------------------------------------------------------------------------------


def true_peak(s: Subject) -> list[Finding]:
    hop, limit = max(1, s.sr // 10), s.limits.true_peak_dbtp
    peaks = true_peaks(s.mix, s.sr, hop, 10 ** (limit / 20))
    over = runs(peaks > 10 ** (limit / 20))
    out = []
    for a, b in _join([(i * hop / s.sr, j * hop / s.sr) for i, j in over], 1.0):
        top = 2 * db(float(peaks[round(a * s.sr / hop) : round(b * s.sr / hop)].max()))
        out.append(
            s.finding(
                "true_peak", (a, b), "error" if top > 0 else "warning", 0.95,
                measured=top, threshold=limit, unit="dBTP",
                summary=f"Peaks reach {top:+.1f} dBTP between the samples; streaming services ask for {limit:g} dBTP or less",
                suggestion=f"Turn the master down by {top - limit:.1f} dB, or set the limiter ceiling to {limit:g} dBTP with true-peak mode on.",
            )
        )  # fmt: skip
    return out


# -- masking -------------------------------------------------------------------------------------------

LOW_HZ, HIGH_HZ = 30, 200
STRIKE_SEC = 0.18


def _ear_filters(hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centres in Hz, weights) of filters as wide as those of the ear, which are about 30 to 45 Hz wide down here.

    Spaced a quarter of a width apart on the ERB-number scale (Glasberg and Moore, 1990). Every frequency's
    weights add up to one, so energy is neither lost nor counted twice.
    """
    place = 21.4 * np.log10(1 + 0.00437 * hz)
    centres = np.arange(21.4 * np.log10(1 + 0.00437 * LOW_HZ), 21.4 * np.log10(1 + 0.00437 * HIGH_HZ), 0.25)
    weights = np.exp(-np.pi * (place - centres[:, None]) ** 2)  # a bell curve with the area of a band one ERB wide
    weights *= (hz >= LOW_HZ) & (hz <= HIGH_HZ)
    return (10 ** (centres / 21.4) - 1) / 0.00437, weights / np.maximum(weights.sum(0), 1e-12)


def masking(s: Subject) -> list[Finding]:
    drums, basses = s.tracks("drums"), s.tracks("bass")
    if not drums or not basses:
        raise Skip("needs separate drums and bass tracks")
    kicks = np.unique([e.start_sample for t in drums for e in t.events if e.type == "drum_hit" and e.drum == "kick"]).astype(int)
    if len(kicks) < 3:
        raise Skip("too few kick drum hits were found")
    n = int(STRIKE_SEC * s.sr)
    size = 4 * n
    centres, weights = _ear_filters(np.fft.rfftfreq(size, 1 / s.sr))
    window = tukey(n, 0.3)
    parts = [s.sound(drums), s.sound(basses)]

    def powers(x: np.ndarray, at: int) -> np.ndarray:
        clip = x[:, at : at + n]
        clip = np.pad(clip, ((0, 0), (0, n - clip.shape[1]))) * window
        return weights @ (np.abs(np.fft.rfft(clip, size)) ** 2).sum(0)

    kick, bass = (np.array([powers(x, k) for k in kicks]) for x in parts)
    shared, total = 2 * np.minimum(kick, bass), kick + bass
    overlap = shared.sum(1) / np.maximum(total.sum(1), 1e-12)
    clash = np.flatnonzero(overlap > s.limits.masking)
    out = []
    for a, b in _join([(kicks[i] / s.sr, kicks[i] / s.sr + STRIKE_SEC) for i in clash], 2.5):
        here = clash[(kicks[clash] >= a * s.sr - 1) & (kicks[clash] <= b * s.sr)]
        if len(here) < 3:
            continue
        together = float(shared[here].sum() / total[here].sum())
        worst = centres[int(shared[here].sum(0).argmax())]
        out.append(
            s.finding(
                "masking", (a, b), "warning", _trust(drums + basses), [*drums, *basses],
                measured=together, threshold=s.limits.masking, unit="overlap",
                summary=f"Kick and bass share {together:.0%} of their energy between {LOW_HZ} and {HIGH_HZ} Hz, most of it around {worst:.0f} Hz{_caveat(drums + basses)}",
                suggestion=f"Dip the bass by 2 to 4 dB around {worst:.0f} Hz, duck it under the kick, or tune one of them away from the other.",
            )
        )  # fmt: skip
    return out


# -- hum -----------------------------------------------------------------------------------------------

HUM_SEC, HUM_HOP_SEC, HUM_RATE = 4.0, 0.25, 1000
HARMONICS = np.arange(1, 7)
FAINTEST_HUM = 1e-8  # -80 dBFS


def _lines(y: np.ndarray, mains: float) -> tuple[np.ndarray, np.ndarray]:
    """(level, prominence) of six harmonics in every frame of (channels, frames) audio at HUM_RATE.

    Prominence compares the line with the louder quarter of its surroundings, so neither notes next to it nor
    the regular pulse of a drum loop pass for hum. A line that is not a peak of its own has no prominence.
    """
    n, hop = int(HUM_SEC * HUM_RATE), int(HUM_HOP_SEC * HUM_RATE)
    window = np.hanning(n)
    hz = np.fft.rfftfreq(2 * n, 1 / HUM_RATE)
    frames = 1 + (y.shape[1] - n) // hop
    level, ratio = np.zeros((frames, len(HARMONICS))), np.zeros((frames, len(HARMONICS)))
    for i in range(frames):
        p = (np.abs(np.fft.rfft(y[:, i * hop : i * hop + n] * window, 2 * n)) ** 2).mean(0) * 2 / window.sum() ** 2
        for k, f in enumerate(mains * HARMONICS):
            off = np.abs(hz - f)
            line = p[off <= 0.25].max()
            if line >= p[off <= 1].max():
                level[i, k], ratio[i, k] = line, line / max(1e-20, np.percentile(p[(off > 1) & (off <= 6)], 75))
    return level, ratio


def hum(s: Subject) -> list[Finding]:
    if s.seconds < HUM_SEC:
        raise Skip("needs at least 4 seconds of sound")
    y = np.atleast_2d(soxr.resample(s.mix.T.astype(np.float64), s.sr, HUM_RATE).T)
    best: list[tuple[Span, float, float, int, np.ndarray]] = []
    for mains in (50, 60):
        level, ratio = _lines(y, mains)
        there = (ratio >= 10 ** (s.limits.hum_db / 10)) & (level >= FAINTEST_HUM)
        humming = there.sum(1) >= 2
        found = []
        for a, b in runs(humming, int(1 / HUM_HOP_SEC)):
            if humming[a:b].mean() < 0.8:
                continue
            ours = there[a:b].mean(0) >= 0.5
            loud = level[a:b][:, ours].sum(1)
            steady = a + np.flatnonzero(loud >= np.median(loud) / 4)  # half the window hums at the very edge
            if not len(steady):
                continue
            start = 0.0 if steady[0] == 0 else steady[0] * HUM_HOP_SEC + HUM_SEC / 2
            end = s.seconds if steady[-1] == len(level) - 1 else steady[-1] * HUM_HOP_SEC + HUM_SEC / 2
            if end - start >= HUM_SEC:
                found.append(((start, end), 10 * np.log10(np.median(ratio[a:b].max(1))), db(float(np.median(loud))), mains, HARMONICS[ours] * mains))
        if sum(e - b for (b, e), *_ in found) > sum(e - b for (b, e), *_ in best):
            best = found
    return [
        s.finding(
            "hum", span, "warning" if level > -60 else "info", 0.9,
            measured=prominence, threshold=s.limits.hum_db, unit="dB",
            summary=f"{mains} Hz mains hum at {level:.0f} dBFS, with lines at {', '.join(str(h) for h in lines)} Hz",
            suggestion="Check cables, grounding and power supplies near the microphone, or cut those frequencies with a narrow notch filter.",
        )
        for span, prominence, level, mains, lines in best
    ]  # fmt: skip


# -- phase ---------------------------------------------------------------------------------------------

PHASE_HOP_SEC, PHASE_HOPS = 0.1, 4


def _correlation(x: np.ndarray, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """(left/right correlation, power) in 400 ms windows, one per hop."""
    left, right = x[0].astype(np.float64), x[1].astype(np.float64)
    starts = np.arange(0, len(left), hop)
    ll, rr, lr = (np.convolve(np.add.reduceat(p, starts), np.ones(PHASE_HOPS), "valid") for p in (left * left, right * right, left * right))
    return lr / np.maximum(np.sqrt(ll * rr), 1e-20), (ll + rr) / (2 * PHASE_HOPS * hop)


def phase(s: Subject) -> list[Finding]:
    if s.mix.shape[0] != 2:
        raise Skip("needs a stereo recording")
    hop = max(1, int(PHASE_HOP_SEC * s.sr))
    if s.mix.shape[1] < PHASE_HOPS * hop:
        raise Skip("the recording is too short")
    corr, power = _correlation(s.mix, hop)
    against = (corr < s.limits.correlation) & (power > AUDIBLE)
    spans = []
    for a, b in runs(against, 1):
        start = 0.0 if a == 0 else (a + PHASE_HOPS / 2) * hop / s.sr
        end = s.seconds if b == len(corr) else (b - 1 + PHASE_HOPS / 2) * hop / s.sr
        if end - start >= 1:
            spans.append((start, end))
    out = []
    for a, b in _join(spans, 1.0):
        clip = s.cut(s.mix, (a, b)).astype(np.float64)
        middle = float(np.median(corr[int(a * s.sr / hop) : max(int(a * s.sr / hop) + 1, int(b * s.sr / hop) - PHASE_HOPS)]))
        lost = -db(max(1e-6, float(np.mean(clip.mean(0) ** 2) / np.mean(clip**2))))
        guilty = []
        for t in s.scene.tracks:
            if t.name in s.stems:
                part = s.cut(s.stems[t.name], (a, b)).astype(np.float64)
                if np.mean(part**2) > 0.1 * np.mean(clip**2) and np.sum(part[0] * part[1]) < 0:
                    guilty.append(t)
        out.append(
            s.finding(
                "phase", (a, b), "error" if middle < -0.5 else "warning" if middle < -0.2 else "info", 0.9, guilty,
                measured=middle, threshold=s.limits.correlation, unit="correlation",
                summary=f"Left and right work against each other (correlation {middle:.2f}); in mono this passage loses {min(lost, 60):.0f} dB",
                suggestion="Flip the polarity of one channel, or narrow the stereo widening or chorus on that part.",
            )
        )  # fmt: skip
    return out


# -- tempo drift ---------------------------------------------------------------------------------------


def tempo_drift(s: Subject) -> list[Finding]:
    grid = s.scene.beat_grid
    if len(grid) < 8:
        raise Skip("no steady beat was found")
    at, bpm = np.array([b.sample / s.sr for b in grid]), np.array([b.local_bpm for b in grid])
    slope, middle, *_ = theilslopes(bpm, at)
    first, last = float(middle + slope * at[0]), float(middle + slope * at[-1])
    drift = 100 * (last - first) / float(np.median(bpm))
    if abs(drift) <= s.limits.tempo_drift_pct:
        return []
    word = "speeds up" if drift > 0 else "slows down"
    return [
        s.finding(
            "tempo_drift", (at[0], at[-1]), "warning" if abs(drift) > 2 * s.limits.tempo_drift_pct else "info", s.scene.meta.bpm_confidence,
            measured=abs(drift), threshold=s.limits.tempo_drift_pct, unit="%",
            summary=f"The tempo {word} from {first:.1f} to {last:.1f} BPM",
            suggestion="Fine if it is meant to breathe. Otherwise play to a click, or let the DAW follow the beats in this project instead of one fixed tempo.",
        )
    ]  # fmt: skip


# -- buried vocals -------------------------------------------------------------------------------------

VOICE_HOP_SEC = 0.05


def buried_vocals(s: Subject) -> list[Finding]:
    vocals = s.tracks("vocals")
    if not vocals:
        raise Skip("the voice has no track of its own; analyze with quality 'deep' to separate it")
    spoken = [e for t in vocals for e in t.events if e.type == "speech" or (e.type == "sfx" and e.source == "voice_detector")]
    if not spoken:
        raise Skip("no voice was found")
    hop = max(1, int(VOICE_HOP_SEC * s.sr))
    band = butter(4, (1000, min(4000, 0.45 * s.sr)), "bandpass", fs=s.sr, output="sos")
    voice = s.sound(vocals)
    inside, others = (frame_power(sosfiltfilt(band, x), hop) for x in (voice, s.mix - voice))
    active = np.zeros(len(inside), bool)
    for e in spoken:
        active[e.start_sample // hop : e.end_sample // hop + 1] = True
    if not active.any():
        raise Skip("no voice was found")
    active &= inside > np.percentile(inside[active], 95) / 100

    def level(a: int, b: int) -> float:
        here = np.flatnonzero(active[a:b]) + a
        return db(max(1e-20, float(inside[here].sum())) / max(1e-20, float(others[here].sum())))

    phrases = [(a, b) for a, b in runs(active, int(1 / VOICE_HOP_SEC)) if (b - a) * VOICE_HOP_SEC >= 1]
    low = [(a * VOICE_HOP_SEC, b * VOICE_HOP_SEC) for a, b in phrases if level(a, b) < s.limits.vocals_db]
    out = []
    for a, b in _join(low, 4.0):
        gap = level(round(a / VOICE_HOP_SEC), round(b / VOICE_HOP_SEC))
        out.append(
            s.finding(
                "buried_vocals", (a, b), "warning", _trust(vocals), vocals,
                measured=gap, threshold=s.limits.vocals_db, unit="dB",
                summary=f"Between 1 and 4 kHz, where words are understood, the voice is {-gap:.0f} dB below everything else{_caveat(vocals)}",
                suggestion=f"Raise the voice by about {min(6.0, s.limits.vocals_db - gap):.0f} dB there, or dip the instruments by the same amount while it sounds.",
            )
        )  # fmt: skip
    return out


CHECKS: dict[str, Callable[[Subject], list[Finding]]] = {
    "clipping": clipping,
    "true_peak": true_peak,
    "masking": masking,
    "hum": hum,
    "phase": phase,
    "tempo_drift": tempo_drift,
    "buried_vocals": buried_vocals,
}
