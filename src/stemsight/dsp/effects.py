"""Finds sudden sounds that no note, drum hit or word explains, and lifts them out of the stems."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d

from stemsight.audit.coverage import runs

from .blocks import band_power
from .onsets import attack_time, resample

RATE, N_FFT, HOP = 22050, 1024, 110
HOP_SEC = HOP / RATE
N_BANDS = 48
EXPLAINED_SEC = 0.03  # a known onset this close explains a jump in energy
NOTE_SEC, LATE_SEC = 0.04, 0.1  # the same for notes: how much earlier a soft attack, and how much later a smeared one, can be
RINGING_SEC = 0.12  # how long a known hit can hide what else is happening
SMEAR_SEC = 0.1  # how far ahead of itself a separator can spread a hit
TONAL = 0.45  # share of energy in steady lines that a note's onset must have; 99% of real ones do
QUIETEST = 10**-5.0  # -50 dBFS
SHARE_OF_MIX = 10**-1.5  # quieter than -15 dB below the mix is left where it is
FADED = 0.006  # an effect has ended when it is this far (22 dB) below its peak
MARGIN = 1.4  # how far above the background a sound must stay to count as still there
LONGEST_SEC = 12.0
Span = tuple[float, float]


@dataclass
class Effect:
    start: float  # seconds
    end: float
    level_dbfs: float
    centroid_hz: float
    tonal: bool  # most energy in a few steady frequencies, so it may be a note the transcriber missed
    stems: list[str] = field(default_factory=list)


def _bands() -> np.ndarray:
    edges = np.geomspace(40, RATE / 2, N_BANDS + 1) * N_FFT / RATE
    return np.unique(edges.round().astype(int))


def _band_power(y: np.ndarray) -> np.ndarray:
    """(bands, frames) mean-square level; bands add up to the level of the frame."""
    window = librosa.filters.get_window("hann", N_FFT)
    return band_power(y, N_FFT, HOP, _bands()) * (2 / (N_FFT * float(np.sum(window**2))))


class _Stem:
    """Band levels of one stem, with the moments that are already explained."""

    def __init__(self, y: np.ndarray, hits: np.ndarray, notes: np.ndarray, busy: Sequence[Span], foreign: np.ndarray):
        self.y = y
        self.hits, self.notes, self.foreign = hits, notes, foreign
        known = np.sort(np.concatenate([hits, notes]))
        self.p = _band_power(y)
        self.known = known
        n = self.p.shape[1]
        self.clean = np.ones(n, bool)  # frames not covered by a known hit
        for t in known:
            self.clean[max(0, int((t - 0.01) / HOP_SEC)) : max(0, int((t + RINGING_SEC) / HOP_SEC))] = False
        self.busy = np.zeros(n, bool)
        for a, b in busy:
            self.busy[max(0, int(a / HOP_SEC)) : max(0, int(np.ceil(b / HOP_SEC)))] = True

    def level(self, a: int, b: int) -> np.ndarray:
        """Typical band levels in frames a to b, avoiding known hits when it can."""
        a, b = max(0, a), max(0, b)
        if b <= a:
            return np.zeros(self.p.shape[0], np.float32)
        part, clean = self.p[:, a:b], self.clean[a:b]
        return np.median(part[:, clean] if clean.sum() >= 3 else part, axis=1)

    def jumps(self) -> list[int]:
        """Frames where energy jumps and nothing known explains it."""
        recent = np.pad(maximum_filter1d(self.p, 9, axis=1, mode="constant"), ((0, 0), (8, 0)))[:, : self.p.shape[1]]
        rise = np.maximum(self.p - 2 * recent, 0).sum(0)  # against the loudest moment 20 to 60 ms earlier
        before = np.pad(maximum_filter1d(self.p.sum(0), 25), (12, 0))[: self.p.shape[1]]
        hot = (rise > QUIETEST) & (rise > 0.03 * before) & ~self.busy  # a note cut short clicks, but far quieter
        out = []
        for a, b in runs(hot, max_gap=2):
            first = rise[a : min(b, a + 12)]  # a sweep keeps rising in new bands, so judge only how it begins
            f = a + int(np.argmax(first > 0.25 * first.max()))
            t = attack_time(self.y, RATE, f * HOP_SEC, 0.01, 0.035)
            f = f if t is None else int(round(t / HOP_SEC))
            if self._near(self.foreign, f):
                out.append(f)
            elif self._near(self.hits, f) or self._starts_a_note(f):
                continue
            elif not self._is_smear(f, recent):
                out.append(f)
        return out

    def _near(self, times: np.ndarray, frame: int, within: float = EXPLAINED_SEC) -> bool:
        return bool(len(times)) and float(np.min(np.abs(times - frame * HOP_SEC))) <= within

    def _starts_a_note(self, frame: int) -> bool:
        """Whether a known note explains what is new here, which must be made of steady tones or barely audible.

        A rumble can make the transcriber believe that sounding notes start again.
        """
        t = frame * HOP_SEC
        if not np.any((self.notes > t - LATE_SEC) & (self.notes < t + NOTE_SEC)):
            return False
        level, _, lines = _describe(self.y, frame + 4, frame + 38)
        before = float(self.p[:, max(0, frame - 40) : max(1, frame - 4)].sum(0).mean())
        return lines >= TONAL or 10 ** (level / 10) < 0.25 * before

    def _is_smear(self, frame: int, recent: np.ndarray) -> bool:
        """Whether this is only the start of a known onset shortly after, at least 3 dB louder around the same pitch."""
        after = self.known[(self.known > frame * HOP_SEC + 0.01) & (self.known <= frame * HOP_SEC + SMEAR_SEC)]
        if not len(after):
            return False
        k = int(after[0] / HOP_SEC)
        here = self.p[:, frame : max(frame + 1, k - 2)].max(1)
        own = here > 0.5 * maximum_filter1d(self.p[:, k : k + 12].max(1, initial=0), 3)
        rise = float(np.maximum(here - 2 * recent[:, frame], 0)[own].sum())
        return rise <= max(QUIETEST, 0.03 * float(self.p[:, max(0, frame - 12) : frame + 1].sum(0).max()))

    def follow(self, start: int) -> tuple[int, float]:
        """(last frame, peak level) of a sound starting at `start`, letting known onsets come and go."""
        last_known = int((self.known[self.known < start * HOP_SEC - 0.02][-1:].sum()) / HOP_SEC) + 5
        begin = max(start - 20, min(last_known, start - 6))
        background = MARGIN * self.level(begin, start - 2)
        n = min(self.p.shape[1], start + int(LONGEST_SEC / HOP_SEC))
        later = [int(t / HOP_SEC) for t in self.known if start + 8 < t / HOP_SEC < n]
        left = uniform_filter1d(self.p[:, start:n], 9, axis=1, mode="nearest")  # 45 ms, to calm noise
        t = start
        for k in [*later, n]:
            left[:, t - start : k - start] -= background[:, None]
            ring = int(RINGING_SEC / HOP_SEC)
            if k < n:  # what a known onset adds for good, such as a new chord, joins the background
                old, new = self.level(k - 8, k - 2), self.level(k + ring, k + ring + 16)
                background = background + MARGIN * np.where(new > 2 * old, new - old, 0)
            t = k
        clean = self.clean[start:n].copy()
        clean[:4] = True
        left = _connected(np.maximum(left, 0), clean)
        calm = clean & (minimum_filter1d(clean.astype(np.int8), 9, origin=-4, mode="nearest") > 0)  # frames blur 40 ms
        peak = float(left[calm if calm.any() else clean].max())
        end = 0
        for f in np.flatnonzero(left > max(FADED * peak, 0.2 * QUIETEST)):
            if clean[end:f].sum() * HOP_SEC > 0.1 or (f - end) * HOP_SEC > 0.25:  # quiet for a while: it is over
                break
            end = int(f)
        return start + end + 1, peak


def _connected(left: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Level per frame of the sound that starts in frame 0, given (bands, frames) of everything new.

    It may sweep into neighbouring bands, but something new at another pitch, such as a swelling bass, is not part of
    it. While a known hit sounds (`clean` is false), only bands that were loud right before it count.
    """
    loud = left > FADED * left[:, :12].max()
    quiet = quiet_clean = np.where(loud[:, :4].any(1), 0, 99)  # frames, per band: all of them, and the clean ones only
    out = np.zeros(left.shape[1], np.float32)
    for f in range(left.shape[1]):
        if clean[f]:
            here = loud[:, f] & (minimum_filter1d(quiet_clean, 5) <= 12)
            quiet_clean = np.where(here, 0, quiet_clean + 1)
            out[f] = left[quiet_clean <= 12, f].sum()
        else:
            here = loud[:, f] & (quiet <= 6)
            out[f] = left[here, f].sum()
        quiet = np.where(here, 0, quiet + 1)
    return out


@dataclass
class _Piece:
    """One sound as found in one stem, later joined with the same sound in other stems."""

    a: int  # frames
    b: int
    tonal: bool
    peaks: dict[str, float]


def _merge(pieces: list[_Piece]) -> list[_Piece]:
    """Join what starts together, and noise that carries on into more noise, such as the clicks of a crackle."""
    out: list[_Piece] = []
    for p in sorted(pieces, key=lambda p: (p.a, p.b)):
        for q in reversed(out):
            together = p.a - q.a <= 0.06 / HOP_SEC
            goes_on = p.a <= q.b + 0.1 / HOP_SEC and p.tonal == q.tonal
            if together or goes_on:
                if p.tonal == q.tonal:
                    q.b = max(q.b, p.b)
                elif q.tonal:  # the noisy part is the foreign sound; the tones may be notes
                    q.b, q.tonal = p.b, False
                for name, peak in p.peaks.items():
                    q.peaks[name] = max(q.peaks.get(name, 0.0), peak)
                break
        else:
            out.append(p)
    return out


def _describe(y: np.ndarray, a: int, b: int) -> tuple[float, float, float]:
    """(level in dBFS, centroid, share of energy in steady lines) of the sound in frames a to b, without what preceded it."""
    size = 4096
    segment = y[max(0, a * HOP) : b * HOP]
    earlier = y[max(0, a * HOP - size - 1000) : max(0, a * HOP - 400)]

    def spectra(x: np.ndarray) -> np.ndarray:
        x = np.pad(x, (0, max(0, size - len(x))))
        frames = librosa.util.frame(x, frame_length=size, hop_length=size // 2)
        return np.abs(np.fft.rfft(frames * np.hanning(size)[:, None], axis=0)) ** 2

    filled = max(len(segment), size) / max(1, len(segment))  # undo the dilution from padding
    left = np.maximum(spectra(segment) * filled - 1.5 * spectra(earlier).mean(1, keepdims=True), 0)
    total = float(left.sum()) + 1e-30
    level = 10 * np.log10(2 * total / left.shape[1] / (size * np.sum(np.hanning(size) ** 2)) + 1e-12)
    freqs = np.fft.rfftfreq(size, 1 / RATE)
    # A note is a few narrow lines far above their surroundings; noise and sweeps are not.
    lines = float(left[left > 10 * median_filter(left, (31, 1))].sum()) / total
    return float(level), float(freqs @ left.sum(1) / total), lines


def find_effects(
    stems: Mapping[str, np.ndarray],
    mix: np.ndarray,
    sr: int,
    known: Collection[float],
    busy: Mapping[str, Sequence[Span]] | None = None,
    foreign: Collection[float] = (),
    notes: Collection[float] = (),
) -> list[Effect]:
    """Unexplained sounds in (channels, frames) stems.

    `known` holds the start times of drum hits, words and chords, which explain any jump in energy. `notes` holds
    those of notes, which explain only a tonal one. `busy` marks spans per stem where everything is already
    explained, such as someone speaking. `foreign` holds times when a sound is known to strike that is none of
    these, even if a drum strikes together with it.
    """
    if mix.shape[1] < 0.02 * sr:
        return []
    hits, tones, strange = (np.sort(np.asarray(list(t), float)) for t in (known, notes, foreign))
    mono = {k: resample(v.mean(0), sr, RATE) for k, v in stems.items()}
    pieces = []
    for name, y in mono.items():
        if len(y) and float(np.max(np.abs(y))) > 1e-3:
            stem = _Stem(y, hits, tones, (busy or {}).get(name, ()), strange)
            until = -1
            for a in stem.jumps():
                if a >= until:
                    until, peak = stem.follow(a)
                    pieces.append(_Piece(a, until, _describe(y, a, until)[2] > 0.6, {name: peak}))
    mix_level = _band_power(resample(mix.mean(0), sr, RATE)).sum(0)
    out = []
    for piece in _merge(pieces):
        a, b, peaks = piece.a, piece.b, piece.peaks
        around = float(mix_level[max(0, a - 2) : b + 2].mean())
        y = np.sum([mono[k] for k in peaks], axis=0)
        level, centroid, lines = _describe(y, a, b)
        loudest = min(10 ** (level / 10), sum(peaks.values()))  # `level` may include a drum hit that sounds meanwhile
        if (b - a) * HOP_SEC >= 0.03 and loudest > max(QUIETEST, SHARE_OF_MIX * around):
            out.append(Effect(max(0.0, a * HOP_SEC), min(mix.shape[1] / sr, b * HOP_SEC), level, centroid, piece.tonal and lines > 0.6, sorted(peaks)))
    return out


def take_out(
    stems: Mapping[str, np.ndarray], effects: Sequence[Effect], sr: int, known: Collection[float] = ()
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(effects lane, remaining stems). Exactly what leaves a stem enters the lane, so sums are unchanged.

    What was sounding just before and after an effect is taken as background and stays in the stem.
    """
    size = 2 ** round(np.log2(0.023 * sr))
    hop, edge = size // 4, int(0.01 * sr)
    context = int(0.25 * sr)
    times = np.asarray(list(known), float)
    rest = dict(stems)
    lane = np.zeros(next(iter(stems.values())).shape, np.float32)
    n = lane.shape[1]
    for e in effects:
        a, b = max(0, int((e.start - 0.015) * sr)), min(n, int((e.end + 0.02) * sr))
        lo, hi = max(0, a - context), min(n, b + context)
        for name in e.stems:
            segment = rest[name][:, lo:hi]
            if segment.shape[1] < size:
                continue
            spec = librosa.stft(segment, n_fft=size, hop_length=hop)
            power = np.mean(np.abs(spec) ** 2, axis=0)
            at = (np.arange(power.shape[1]) * hop + lo) / sr
            clean = ~np.any(np.abs(at[None] - times[:, None] - 0.04) < 0.055, axis=0) if len(times) else np.ones(len(at), bool)

            def typical(mask: np.ndarray, power: np.ndarray = power, clean: np.ndarray = clean) -> np.ndarray:
                pick = mask & clean if (mask & clean).sum() >= 3 else mask
                return np.median(power[:, pick], axis=1) if pick.any() else np.zeros(power.shape[0])

            before, after = typical(at < a / sr - 0.012), typical(at > b / sr + 0.012)
            blend = np.clip((at - a / sr) / max(1e-6, (b - a) / sr), 0, 1)
            background = before[:, None] * (1 - blend) + after[:, None] * blend
            extra = np.maximum(power - 1.5 * background, 0)
            inside = clean & (at >= a / sr) & (at <= b / sr)
            if inside.sum() >= 2:  # assume the effect carries on steadily underneath a drum hit
                known_frames = np.flatnonzero(inside)
                for f in np.flatnonzero(~clean & (at >= a / sr) & (at <= b / sr)):
                    j = np.clip(np.searchsorted(known_frames, f), 1, len(known_frames) - 1)
                    extra[:, f] = np.minimum(extra[:, f], np.maximum(extra[:, known_frames[j - 1]], extra[:, known_frames[j]]))
            moved = librosa.istft(spec * (extra / (power + 1e-20)), hop_length=hop, n_fft=size, length=segment.shape[1])
            window = np.zeros(segment.shape[1], np.float32)
            window[a - lo : b - lo] = 1
            ramp = min(edge, (b - a) // 2)
            if a > 0:
                window[a - lo : a - lo + ramp] = np.linspace(0, 1, ramp)
            if b < n:
                window[b - lo - ramp : b - lo] = np.linspace(1, 0, ramp)
            moved = (moved * window).astype(np.float32)
            rest[name] = rest[name].copy()
            rest[name][:, lo:hi] -= moved
            lane[:, lo:hi] += moved
    return lane, rest
