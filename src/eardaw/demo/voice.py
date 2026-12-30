"""A small robot voice. Its words are made from formants and noise, so where each one begins and ends is known to the sample."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

FRAME_SEC = 0.005
# (F1, F2, F3) in Hz, how loud the voice is, how loud the noise is, which noise, milliseconds. A second triple is where a glide ends.
_SOUNDS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int] | None, float, float, str, int]] = {
    "AA": ((730, 1090, 2440), None, 1.0, 0.0, "", 130), "AE": ((660, 1720, 2410), None, 1.0, 0.0, "", 130), "AH": ((620, 1190, 2390), None, 0.9, 0.0, "", 75),
    "EH": ((530, 1840, 2480), None, 1.0, 0.0, "", 110), "IY": ((280, 2250, 2950), None, 0.9, 0.0, "", 130), "UW": ((310, 900, 2240), None, 0.9, 0.0, "", 130),
    "OW": ((540, 950, 2450), (350, 800, 2300), 1.0, 0.0, "", 190), "EY": ((500, 1900, 2550), (300, 2250, 2950), 1.0, 0.0, "", 160), "AW": ((720, 1150, 2440), (350, 850, 2300), 1.0, 0.0, "", 210),
    "R": ((330, 1150, 1500), None, 0.7, 0.0, "", 80), "L": ((360, 1050, 2700), None, 0.6, 0.0, "", 75), "Y": ((270, 2200, 3000), None, 0.6, 0.0, "", 60),
    "M": ((250, 1000, 2200), None, 0.45, 0.0, "", 80), "N": ((250, 1500, 2400), None, 0.45, 0.0, "", 80), "V": ((280, 1100, 2300), None, 0.4, 0.05, "f", 65),
    "HH": ((500, 1500, 2500), None, 0.0, 0.25, "h", 65), "S": ((300, 1700, 2600), None, 0.0, 0.30, "s", 120), "JH": ((280, 1900, 2600), None, 0.25, 0.30, "sh", 70),
    "-": ((400, 1500, 2500), None, 0.0, 0.0, "", 45), "K!": ((400, 1900, 2400), None, 0.0, 0.35, "sh", 30), "T!": ((400, 1800, 2600), None, 0.0, 0.35, "s", 30), "D!": ((300, 1700, 2600), None, 0.3, 0.15, "s", 30),
}  # fmt: skip
SPELLING = {
    "hello": "HH AH L OW", "agent": "EY - JH AH N - T!", "can": "K! AE N", "you": "Y UW", "hear": "HH IY R", "me": "M IY",
    "now": "N AW", "know": "N OW", "every": "EH V R IY", "sound": "S AW N D!",
}  # fmt: skip
_BANDS = {"s": (4500, 9000), "sh": (2000, 5500), "f": (1200, 9000)}


def _smooth(x: np.ndarray, frames: int) -> np.ndarray:
    return np.convolve(np.pad(x, frames // 2, "edge"), np.ones(frames) / frames, "valid")[: len(x)]


def word(text: str, pitch: tuple[float, float], sr: int, rng: np.random.Generator) -> np.ndarray:
    """One word from `SPELLING`, with the pitch moving between two frequencies."""
    hop = round(FRAME_SEC * sr)
    rows = []
    for name in SPELLING[text].split():
        begin, end, voice, noise, kind, ms = _SOUNDS[name]
        n = round(ms / 1000 / FRAME_SEC)
        for i in range(n):
            at = i / max(1, n - 1)
            rows.append((*(a + (b - a) * at for a, b in zip(begin, end or begin, strict=True)), voice, *(noise * (kind == k) for k in ("s", "sh", "f", "h"))))
    track = np.array(rows).T
    track = np.array([_smooth(x, 9) if i < 3 else _smooth(x, 3) for i, x in enumerate(track)])
    n = track.shape[1] * hop

    def per_sample(x: np.ndarray) -> np.ndarray:
        return np.interp(np.arange(n), (np.arange(len(x)) + 0.5) * hop, x)

    phase = np.cumsum(np.linspace(*pitch, n) * (1 + 0.01 * np.sin(2 * np.pi * 5 * np.arange(n) / sr))) / sr
    buzz = lfilter([1], [1, -0.96], np.diff(np.floor(phase), prepend=0.0) - np.mean(pitch) / sr)
    source = per_sample(track[3]) * buzz + per_sample(track[7]) * 0.5 * rng.standard_normal(n)
    out = np.zeros(n)
    for row, width, gain in zip(range(3), (80, 100, 140), (1.0, 0.7, 0.4), strict=True):
        state = np.zeros(2)
        for i, hz in enumerate(track[row]):
            r = np.exp(-np.pi * width / sr)
            a = [1.0, -2 * r * np.cos(2 * np.pi * hz / sr), r * r]
            part, state = lfilter([gain * (1 - r) * 4], a, source[i * hop : (i + 1) * hop], zi=state)
            out[i * hop : (i + 1) * hop] += part
    out /= max(1e-9, float(np.max(np.abs(out))))
    for row, kind in ((4, "s"), (5, "sh"), (6, "f")):
        if track[row].any():
            out += per_sample(track[row]) * sosfilt(butter(4, _BANDS[kind], "band", fs=sr, output="sos"), rng.standard_normal(n))
    edge = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.006 * sr), 0, 1)
    return edge * out / float(np.max(np.abs(out)))
