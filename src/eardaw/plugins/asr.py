"""Shared plumbing for speech-to-text plugins: which audio the model hears, and where its words belong."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .base import AudioBuffer, TranscriptSegment, WordSpan

RATE = 16000
JOIN_SEC, LONGEST_SEC = 3.0, 28.0  # Whisper listens in 30 s windows, so short regions share one
MARGIN_SEC = 0.25
FADE = 80  # samples

WHISPER_LANGUAGES = tuple(
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu hy id is it "
    "ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn "
    "so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo yue zh".split()
)


@dataclass(frozen=True, slots=True)
class RawWord:
    text: str
    start: float  # seconds within the clip
    end: float
    probability: float


@dataclass(frozen=True, slots=True)
class RawSegment:
    text: str
    start: float
    end: float
    words: Sequence[RawWord]
    confidence: float


def estimated_words(text: str, clip: np.ndarray) -> list[RawWord]:
    """Times for a recognizer that gives none: the words share the stretch with sound in it, longer words getting more."""
    words = text.split()
    if not words:
        return []
    hop = RATE // 100
    n = max(1, len(clip) // hop)
    level = np.sqrt(np.mean(np.resize(clip, n * hop).reshape(n, hop) ** 2, axis=1))
    loud = np.flatnonzero(level > 0.05 * level.max()) if level.max() > 0 else np.array([0, n - 1])
    start, end = loud[0] * hop / RATE, (loud[-1] + 1) * hop / RATE
    edges = start + (end - start) * np.concatenate([[0], np.cumsum([len(w) + 1 for w in words])]) / sum(len(w) + 1 for w in words)
    return [RawWord(w, float(a), float(b), 0.5) for w, a, b in zip(words, edges[:-1], edges[1:], strict=True)]


Run = Callable[[np.ndarray, str | None], tuple[Sequence[RawSegment], str | None]]


def _group(regions: Sequence[tuple[int, int]], n: int, sr: int) -> list[list[tuple[int, int]]]:
    groups: list[list[tuple[int, int]]] = []
    for a, b in sorted((max(0, a), min(n, b)) for a, b in regions):
        if b <= a:
            continue
        if groups and a - groups[-1][-1][1] <= JOIN_SEC * sr and b - groups[-1][0][0] <= LONGEST_SEC * sr:
            groups[-1].append((a, b))
        else:
            groups.append([(a, b)])
    return groups


def _clip(mono: np.ndarray, group: Sequence[tuple[int, int]], sr: int) -> np.ndarray:
    """The group's audio at 16 kHz with everything between its regions silenced."""
    import soxr

    first, last = group[0][0], group[-1][1]
    gain = np.zeros(last - first, np.float32)
    for a, b in group:
        w = np.ones(b - a, np.float32)
        ramp = min(FADE, (b - a) // 2)
        if ramp:
            w[:ramp] = np.linspace(0, 1, ramp)
            w[-ramp:] = w[:ramp][::-1]
        gain[a - first : b - first] = np.maximum(gain[a - first : b - first], w)
    clip = mono[first:last] * gain
    return clip if sr == RATE else np.asarray(soxr.resample(clip, sr, RATE), np.float32)


def transcribe_regions(audio: AudioBuffer, regions: Sequence[tuple[int, int]], run: Run, language: str | None = None) -> list[TranscriptSegment]:
    """Call `run(clip, language)` on 16 kHz mono clips and place its words back on the timeline of `audio`.

    With no language given, the clip with the most speech decides it for the whole recording.
    """
    n, sr = audio.samples.shape[1], audio.sample_rate
    groups = _group(regions, n, sr)
    mono = audio.samples.mean(0)
    order = sorted(range(len(groups)), key=lambda i: -sum(b - a for a, b in groups[i]))
    out: list[TranscriptSegment] = []
    for i in order:
        group = groups[i]
        first, last = group[0][0], group[-1][1]
        segments, heard = run(_clip(mono, group, sr), language)
        language = language or heard

        def place(sec: float, first: int = first, last: int = last) -> int:
            return int(np.clip(first + round(sec * sr), first, last))

        for s in segments:
            words = []
            for w in s.words:
                a = place(w.start)
                b = max(a, place(w.end))
                near = any(a < end + MARGIN_SEC * sr and b > start - MARGIN_SEC * sr for start, end in group)
                if w.text.strip() and near:
                    words.append(WordSpan(w.text.strip(), a, b, float(np.clip(w.probability, 0, 1)), "model"))
            text = " ".join(w.text for w in words) if s.words else s.text.strip()
            if text:
                start = words[0].start_sample if words else place(s.start)
                end = max(start, words[-1].end_sample if words else place(s.end))
                out.append(TranscriptSegment(text, start, end, words, float(np.clip(s.confidence, 0, 1)), heard or language))
    return sorted(out, key=lambda s: s.start_sample)
