"""Balances the books: every part adds up to the recording, and whatever no event explains gets one.

Two things are not news. A sound that fades out after its event still belongs to it. And separation is never
perfect, so a faint copy of a known sound shows up on other tracks; such a leak points to the event it came from.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.ndimage import uniform_filter1d

from stemsight.audit.coverage import (
    MIN_SEC,
    Region,
    event_coverage_pct,
    ring_out,
    runs,
    significant_regions,
    uncovered_regions,
)
from stemsight.audit.residual import compute_residual, energy_shares, null_test
from stemsight.dsp.blocks import band_power
from stemsight.dsp.fx import spectral_centroid
from stemsight.schema import Event, NullTestResult, ResidualAudit, ResidualRegion, TrackAudit

from .events import Clock, sfx_event, unclassified_event
from .naming import Namer

JOIN_SEC = 0.25  # leftovers this close together are one event
HIDDEN = 2.0  # a leak has at least this many times (3 dB) more power beside it, at the same moment and pitch
LEAK_SHARE = 0.8  # of a leftover's energy that must be hidden this way
BANDS_HZ = np.geomspace(40, 16000, 25)
N_FFT, HOP = 2048, 512
Span = tuple[int, int]


def covering(events: Sequence[Event], unknown: bool = False) -> list[Span]:
    """What counts as explained. A chord symbol says nothing about which sounds were heard under it.

    With `unknown`, sounds already reported without a name count too.
    """
    skip = ("chord",) if unknown else ("chord", "unclassified")
    return [(e.start_sample, e.end_sample) for e in events if e.type not in skip]


class _Known:
    """The reported sound on every track, to tell a leak from something new."""

    def __init__(self, stems: Mapping[str, np.ndarray], spans: Mapping[str, Sequence[Span]], events: Mapping[str, Sequence[Event]], sr: int):
        self.stems, self.spans, self.events, self.sr = stems, spans, events, sr
        top = min(BANDS_HZ[-1], 0.45 * sr)
        self.edges = np.unique(np.round(BANDS_HZ[BANDS_HZ <= top] * N_FFT / sr).astype(int))

    def _power(self, x: np.ndarray, a: int, b: int) -> np.ndarray:
        return np.sum([band_power(c[a:b], N_FFT, HOP, self.edges) for c in x], axis=0)

    def split(self, audio: np.ndarray, region: Region, own: str | None = None) -> tuple[list[tuple[Region, Event]], list[Region]]:
        """`region` of `audio` divided into leaks, each with the event it came from, and sounds of their own."""
        a, b, _ = region
        power = self._power(audio, a, b)
        centres = a + np.arange(power.shape[1]) * HOP
        beside = {}
        for name, x in self.stems.items():
            if name == own:
                continue
            inside = np.zeros(len(centres), bool)
            for s, e in self.spans[name]:
                if s < b and e > a:
                    inside |= (centres >= s - HOP) & (centres <= e + HOP)
            if inside.any():
                beside[name] = self._power(x, a, b) * inside
        if not beside:
            return [], [region]
        hidden = power * (_calm(np.sum(list(beside.values()), axis=0)) >= HIDDEN * _calm(power))
        smooth = np.ones(5)
        is_new = np.convolve(hidden.sum(0), smooth, "same") < LEAK_SHARE * np.convolve(power.sum(0), smooth, "same")

        leaks, new, done = [], [], a
        for first, last in [*runs(is_new), (len(centres), len(centres))]:
            s, e = min(b, a + first * HOP), min(b, a + last * HOP)
            if first < last and e - s < MIN_SEC * self.sr:
                continue
            if s > done:
                piece = power[:, (done - a) // HOP : (s - a) // HOP + 1]
                track = max(beside, key=lambda k: float(np.minimum(piece, beside[k][:, (done - a) // HOP : (s - a) // HOP + 1]).sum()))
                near = [v for v in self.events[track] if v.type != "chord" and v.start_sample < s]
                cause = max(near, key=lambda v: (min(s, v.end_sample) - max(done, v.start_sample), v.start_sample), default=None)
                part = (done, s, _level(audio[:, done:s]))
                if cause:
                    leaks.append((part, cause))
                else:
                    new.append(part)
            if e > s:
                new.append((s, e, _level(audio[:, s:e])))
            done = e
        return leaks, new


def _calm(power: np.ndarray) -> np.ndarray:
    """(bands, frames) averaged over neighbouring bands and 60 ms, because noise jumps from frame to frame."""
    return uniform_filter1d(uniform_filter1d(power, 3, axis=0), 5, axis=1)


def _level(x: np.ndarray) -> float:
    return float(10 * np.log10(max(float(np.mean(x.astype(np.float64) ** 2)), 1e-20)))


def _join(regions: Sequence[Region], sr: int) -> list[Region]:
    out: list[Region] = []
    for a, b, level in regions:
        if out and a - out[-1][1] < JOIN_SEC * sr:
            first, last, before = out[-1]
            power = (10 ** (before / 10) * (last - first) + 10 ** (level / 10) * (b - a)) / (last - first + b - a)
            out[-1] = (first, b, float(10 * np.log10(power)))
        else:
            out.append((a, b, level))
    return out


def _leftover(clock: Clock, track: str, audio: np.ndarray, region: Region, reason: str, namer: Namer, in_music: bool) -> Event:
    a, b, level = region
    clip = audio[:, a:b]
    tags = namer.tags(clip, clock.sr)[:5]
    if names := namer.names(tags, in_music):
        return sfx_event(clock, track, a / clock.sr, b / clock.sr, names, level, "residual_audit" if track == "residual" else "coverage_audit")
    centroid = spectral_centroid(clip, clock.sr).value or 0.0
    return unclassified_event(clock, track, a / clock.sr, b / clock.sr, reason, level, centroid, namer.hints(tags, in_music))


def balance(
    mix: np.ndarray,
    stems: Mapping[str, np.ndarray],
    events: dict[str, list[Event]],
    clock: Clock,
    namer: Namer,
    heard_in_mix: Sequence[Event] = (),
    is_musical: Callable[[float], bool] = lambda sec: False,
    within: Span | None = None,
) -> tuple[np.ndarray, ResidualAudit]:
    """The residual and its audit. Adds an event to `events` for every significant leftover.

    `heard_in_mix` are events, such as speech over music in fast mode, whose sound is still spread over all stems.
    With `within`, all of the audio is context, but the shares count only those samples.
    """

    def leftover(track: str, audio: np.ndarray, region: Region, reason: str) -> Event:
        return _leftover(clock, track, audio, region, reason, namer, is_musical((region[0] + region[1]) / 2 / clock.sr))

    residual = compute_residual(mix, stems)
    test = null_test(mix, stems, residual)
    lo, hi = within or (0, mix.shape[1])
    shares = energy_shares(mix[:, lo:hi], {k: v[:, lo:hi] for k, v in stems.items()}, residual[:, lo:hi])

    spread = covering(heard_in_mix)
    spans = {k: ring_out(x, [*covering(events[k]), *spread], clock.sr) for k, x in stems.items()}
    reported = {k: ring_out(x, [*covering(events[k], unknown=True), *spread], clock.sr) for k, x in stems.items()}
    known = _Known(stems, reported, {k: list(events[k]) for k in stems}, clock.sr)
    per_track, covered = [], 0.0
    for name, x in stems.items():
        pct = event_coverage_pct(x[:, lo:hi], [(a - lo, b - lo) for a, b in spans[name]], clock.sr)
        covered += shares.per_stem_energy[name] * (pct or 0.0)
        leaked, new = 0.0, []
        for region in uncovered_regions(x, reported[name], clock.sr, mix):
            leaks, own = known.split(x, region, own=name)
            leaked += sum(float(np.sum(x[:, max(a, lo) : min(b, hi)].astype(np.float64) ** 2)) for (a, b, _), _ in leaks if a < hi and b > lo)
            new += own
        energy = shares.per_stem_energy[name]
        per_track.append(
            TrackAudit(
                track=name,
                energy=energy,
                projection_pct=shares.per_stem_pct[name],
                event_coverage_pct=pct,
                bleed_pct=min(100.0, 100 * leaked / energy) if energy else None,
            )
        )
        events[name] += [leftover(name, x, region, "uncovered_stem_energy") for region in _join(new, clock.sr)]

    regions, new = [], []
    for region in significant_regions(residual, mix, clock.sr):
        a, b, _ = region
        e = next((e for e in heard_in_mix if min(b, e.end_sample) - max(a, e.start_sample) > 0.8 * (b - a)), None)
        leaks, own = ([(region, e)], []) if e else known.split(residual, region)
        regions += [ResidualRegion(start_sample=a, end_sample=b, level_dbfs=level, event_id=e.id) for (a, b, level), e in leaks]
        new += own
    for region in _join(new, clock.sr):
        e = leftover("residual", residual, region, "significant_residual")
        events["residual"].append(e)
        regions.append(ResidualRegion(start_sample=region[0], end_sample=region[1], level_dbfs=region[2], event_id=e.id))
    regions.sort(key=lambda r: r.start_sample)

    energy = sum(shares.per_stem_energy.values())
    audit = ResidualAudit(
        mix_energy=shares.mix_energy,
        named_tracks_pct=None if shares.residual_pct is None else 100 - shares.residual_pct,
        residual_pct=shares.residual_pct,
        residual_to_mix_db=shares.residual_to_mix_db,
        per_track=per_track,
        null_test=NullTestResult(peak_error=test.peak_error, tolerance=test.tolerance, passed=test.passed),
        event_coverage_pct=min(100.0, covered / energy) if energy else None,
        significant_residual_regions=regions,
    )
    return residual, audit
