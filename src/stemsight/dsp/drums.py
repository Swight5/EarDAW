"""Names drum hits from how each frequency band rises and dies away. Several drums can strike at once."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stemsight.schema.models import Drum

from .blocks import band_power
from .onsets import attack_time, pick_peaks

RATE = 44100
HOP = 220  # 5 ms
HOP_SEC = HOP / RATE
LEAD = 10 * HOP
BANDS = {"low": (35, 110), "mid": (110, 350), "upper": (350, 2000), "crack": (2000, 6000), "air": (7000, 11000), "top": (11000, 16000)}
MAIN_BANDS = {"kick": ("low", "mid"), "tom": ("low", "mid"), "snare": ("crack",), "hihat": ("air", "top"), "cymbal": ("air", "top"), "other": tuple(BANDS)}
LEAK = 0.1  # measured: real hits hold 11% or more of the mix even after rough separation, most leaked notes less


@dataclass
class DrumHit:
    time: float  # seconds
    end: float
    drum: Drum
    velocity: int
    confidence: float


@dataclass
class _Hit:
    time: float
    frame: int
    rise: dict[str, float]  # power gained in each band
    decay: dict[str, float]  # seconds for each band to fall 10 dB


def _band_power(y: np.ndarray) -> dict[str, np.ndarray]:
    edges = sorted({f for band in BANDS.values() for f in band})
    power = band_power(y, 1024, HOP, [int(np.ceil(f * 1024 / RATE)) for f in edges])
    return {name: power[edges.index(lo)] for name, (lo, _) in BANDS.items()}


def _find_hits(bands: dict[str, np.ndarray]) -> list[_Hit]:
    """Onsets where any band jumps, so a quiet hi-hat is found even under a loud kick."""
    loudest = max(float(v.max()) for v in bands.values())
    levels, strength = {}, 0.0
    for name, p in bands.items():
        level = 10 * np.log10(p + max(1e-4 * float(p.max()), 10**-5.2 * loudest))
        jump = np.maximum(np.concatenate([level[2:], [level[-1]] * 2]) - np.concatenate([[level[0]] * 2, level[:-2]]), 0)
        levels[name] = level
        strength = strength + np.where(jump > 3, jump, 0)
    frames = pick_peaks(np.asarray(strength), delta=0.06, gap_sec=0.04)
    hits = []
    for i, f in enumerate(frames):
        stop = int(frames[i + 1]) - 2 if i + 1 < len(frames) else len(strength)  # type: ignore[arg-type]
        rise, decay = {}, {}
        for name, p in bands.items():
            before = float(p[max(0, f - 6) : max(1, f - 1)].min())
            peak = f - 1 + int(np.argmax(p[max(0, f - 1) : f + 8])) if f else int(np.argmax(p[:8]))
            peak = min(peak, len(p) - 1)
            gained = float(p[peak]) - before
            rise[name] = gained if gained > 0.6 * before and gained > 10**-5.2 * loudest else 0.0
            added = p[peak:stop] - before  # so a cymbal still ringing underneath does not hide the decay
            fallen = np.flatnonzero(added < gained / 10)
            if len(fallen):
                decay[name] = fallen[0] * HOP_SEC
            else:  # cut short by the next hit: extend the slope seen so far
                drop = 10 * np.log10(gained / max(float(added[-3:].mean()), 1e-30)) if len(added) > 3 and gained > 0 else 0.0
                decay[name] = len(added) * HOP_SEC * 10 / max(float(drop), 0.5)
        if any(rise.values()):
            hits.append(_Hit(f * HOP_SEC, int(f), rise, decay))
    return hits


def _drums_in(h: _Hit, loudest: dict[str, float]) -> list[tuple[Drum, float, float]]:
    """(drum, power, confidence) for everything struck in one hit.

    Limits sit in the gaps measured over 100 random kits, as dB between bands:
      crack/mid    snare -13 and up, kick plus hi-hat -26 and down
      upper/crack  snare -12 and up, hi-hat or cymbal alone -25 and down
      top/crack    snare mostly under -10, snare plus hi-hat mostly above
      mid decay    kick 20-40 ms, tom 90-160 ms to fall 10 dB
    """
    low, mid, upper, crack, air, top = (h.rise[k] for k in BANDS)
    body, bright = low + mid, air + top
    out: list[tuple[Drum, float, float]] = []

    def sure(ratio: float, limit: float) -> float:
        """0.5 at the decision limit, rising to 0.98 when 9 dB clear of it."""
        return float(np.clip(0.5 + abs(10 * np.log10((ratio + 1e-9) / limit)) / 18, 0.5, 0.98))

    kick_like = low > 0.2 * mid
    snare = crack > (0.06 if kick_like else 0.015) * mid and crack > 0 and upper > 0.015 * crack and h.decay["crack"] < 0.2
    if snare:
        out.append(("snare", mid + upper + crack, min(sure(upper / crack, 0.015), sure(crack / (mid + 1e-12), 0.015))))
    if body > 0.003 * max(loudest["low"], loudest["mid"]) and body > 0.05 * (crack + bright):
        if snare:
            if low > 0.4 * mid and low > 0.06 * loudest["low"]:
                out.append(("kick", low, sure(low / (mid + 1e-12), 0.4)))
        elif h.decay["mid"] > 0.065 and low < 2 * mid:
            out.append(("tom", body, sure(h.decay["mid"], 0.065)))
        else:
            out.append(("kick", body, sure(h.decay["mid"], 0.065)))
    if bright > 0.004 * (loudest["air"] + loudest["top"]) and (top > 0.11 * crack if snare else bright > 5e-4 * body):
        long = h.decay["air"] > 0.13
        confidence = sure(top / crack, 0.11) if snare else sure(h.decay["air"], 0.13)
        out.append(("cymbal" if long else "hihat", bright + (0 if snare else crack), confidence))
    total = sum(h.rise.values())
    return out or ([("other", total, 0.3)] if total > 0.02 * sum(loudest.values()) else [])


def _keeps_going(h: _Hit, bands: dict[str, np.ndarray]) -> bool:
    """A struck object fades. Sound that holds its level for 300 ms was not struck."""
    p = bands[max(h.rise, key=lambda k: h.rise[k])]
    later = p[h.frame + 55 : h.frame + 65]
    early = p[h.frame + 4 : h.frame + 14]
    return len(later) == 10 and float(later.mean()) > 0.6 * float(early.mean())


def _prepare(x: np.ndarray, sr: int) -> np.ndarray:
    """At the working rate, with silence first so that a hit at time zero shows a rise."""
    y = np.asarray(x, np.float32)
    if sr != RATE and len(y):
        import soxr

        y = soxr.resample(y, sr, RATE)
    return np.concatenate([np.zeros(LEAD, np.float32), y])


def _gain(p: np.ndarray, frame: int) -> float:
    return max(0.0, float(p[max(0, frame - 1) : frame + 9].max()) - float(p[max(0, frame - 8) : max(1, frame - 2)].min()))


def classify_drums(x: np.ndarray, sr: int, mix: np.ndarray | None = None) -> list[DrumHit]:
    """Drum hits in mono audio, sorted by time.

    With `x` a separated stem, pass the mono `mix` it came from: notes that leaked into the stem are then
    told apart from hits, because a leak holds only a small share of what the mix does at that moment.
    """
    y = _prepare(x, sr)
    if len(y) < 1024 + LEAD or np.max(np.abs(y)) < 1e-3:
        return []
    bands = _band_power(y)
    whole = None if mix is None else _band_power(_prepare(mix, sr))
    hits = _find_hits(bands)
    loudest = {k: max((h.rise[k] for h in hits), default=0.0) + 1e-12 for k in BANDS}
    found = []
    for i, h in enumerate(hits):
        crowded = i + 1 < len(hits) and hits[i + 1].frame - h.frame < 66
        if not crowded and _keeps_going(h, bands):
            continue
        t = attack_time(y, RATE, h.time, 0.02, 0.02)
        for drum, power, confidence in _drums_in(h, loudest):
            if whole is not None:
                own, total = (sum(_gain(b[k], h.frame) for k in MAIN_BANDS[drum]) for b in (bands, whole))
                if own < LEAK * total:
                    continue
            found.append((h.time if t is None else t, h, drum, power, confidence))
    top: dict[str, float] = {}
    for _, _, drum, power, _ in found:
        top[drum] = max(top.get(drum, 0.0), power)
    main_band = {"kick": "low", "snare": "crack", "hihat": "air", "cymbal": "air", "tom": "mid", "other": "upper"}
    out = []
    for t, h, drum, power, confidence in found:
        velocity = int(np.clip(round(127 * 10 ** (10 * np.log10(power / top[drum]) / 40)), 1, 127))
        length = float(np.clip(2 * h.decay[main_band[drum]], 0.03, 2.0))
        t = max(0.0, t - LEAD / RATE)
        out.append(DrumHit(t, min(t + length, (len(y) - LEAD) / RATE), drum, velocity, round(confidence, 3)))
    return sorted(out, key=lambda d: (d.time, d.drum))
