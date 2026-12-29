"""Finds voices, has them transcribed, and checks every word against the audio before believing it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from stemsight.audit.coverage import runs
from stemsight.dsp.onsets import resample
from stemsight.dsp.prosody import emphasis, measure_prosody, track_pitch, voice_mode
from stemsight.models.vad import CHUNK_SEC, speech_probability, speech_regions
from stemsight.plugins import (
    AudioBuffer,
    PluginContext,
    PluginUnavailable,
    TranscriberPlugin,
    TranscriptSegment,
    WordSpan,
)
from stemsight.plugins.pool import Pool
from stemsight.schema import Diagnostic, Severity, SpeechEvent, Word, event_id

from .content import Content, listen

HOP_SEC = 0.01
VOICE = 0.1  # measured: real speech and singing score 0.15 and up, chords and synths 0.02
SUNG_SEC = 0.3  # shortest held pitch that can start a voice region by itself
QUIET_DB = -50.0
WITHIN_DB = 30.0  # voice energy lies within this much of the loudest moment nearby
CLOSURE_SEC = 0.12  # silences up to this long occur inside words, as in "stop it"
LATE_SEC = 0.15
NEW_EVENT_SEC = 1.0
Source = Literal["vocals_stem", "mix"]


@dataclass
class Heard:
    events: list[SpeechEvent] = field(default_factory=list)
    voice_spans: list[tuple[int, int]] = field(default_factory=list)  # samples
    plugin: type[TranscriberPlugin] | None = None
    model_name: str = ""
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def note(self, severity: Severity, code: str, message: str, span: tuple[int, int] | None = None) -> None:
        a, b = span or (None, None)
        self.diagnostics.append(Diagnostic(severity=severity, code=code, stage="speech", message=message, start_sample=a, end_sample=b))


def _levels(x: np.ndarray, sr: int) -> np.ndarray:
    """Level in dBFS every 10 ms over 20 ms."""
    n = int(np.ceil(len(x) / sr / HOP_SEC))
    total = np.concatenate([[0], np.cumsum(x.astype(np.float64) ** 2)])
    centre = np.arange(n) * HOP_SEC + HOP_SEC / 2
    a = np.clip(((centre - 0.01) * sr).astype(int), 0, len(x))
    b = np.clip(((centre + 0.01) * sr).astype(int), 0, len(x))
    return 10 * np.log10((total[b] - total[a]) / np.maximum(b - a, 1) + 1e-12)


def voice_spans(x: np.ndarray, sr: int, probability: np.ndarray, content: Content) -> list[tuple[int, int]]:
    """Sample ranges with a voice: speech by itself, and held pitches where the tagger also hears a voice."""
    spoken = speech_regions(x, sr, probability)
    level = _levels(x, sr)
    n = len(level)
    mask = np.zeros(n, bool)
    for a, b in spoken:
        mask[int(a / sr / HOP_SEC) : int(np.ceil(b / sr / HOP_SEC))] = True
    if np.any(content.voice >= VOICE) and n:
        pitched = ~np.isnan(np.resize(np.append(track_pitch(resample(x, sr, 16000)), np.nan), n))
        pitched &= level > max(QUIET_DB, float(np.percentile(level, 95)) - WITHIN_DB)
        for a, b in runs(pitched, max_gap=int(CLOSURE_SEC / HOP_SEC)):
            mid = (a + b) / 2 * HOP_SEC
            near = np.abs(content.starts + 1.0 - mid) <= 1.5 + (b - a) / 2 * HOP_SEC
            if (b - a) * HOP_SEC >= SUNG_SEC and np.any(content.voice[near] >= VOICE):
                mask[a:b] = True
    return [(int(a * HOP_SEC * sr), min(len(x), int(b * HOP_SEC * sr))) for a, b in runs(mask, max_gap=int(0.6 / HOP_SEC))]


def _transcribe(audio: AudioBuffer, spans: list[tuple[int, int]], plugins: Sequence[type[TranscriberPlugin]], ctx: PluginContext, language: str | None, out: Heard, pool: Pool) -> Sequence[TranscriptSegment]:
    for cls in plugins:
        try:
            ready = cls.availability(ctx)
            if not ready.ok:
                raise PluginUnavailable(ready.reason or "not available")
            with pool.use(cls, ctx, lambda text: out.note("warning", "PLUGIN_CLOSE_FAILED", text)) as plugin:
                result = list(plugin.transcribe(audio, spans, ctx, language))
                out.plugin, out.model_name = cls, plugin.model_name
            return result
        except PluginUnavailable as e:
            out.note("info", "ASR_UNAVAILABLE", f"{cls.id}: {e}")
        except Exception as e:  # third-party code may fail in any way
            out.note("warning", "ASR_FAILED", f"{cls.id} crashed: {type(e).__name__}: {e}")
    for span in spans:
        out.note("warning", "SPEECH_NOT_TRANSCRIBED", "a voice was found here, but no speech recognizer could run", span)
    return []


def _place_words(words: Sequence[WordSpan], level: np.ndarray, sr: int) -> list[tuple[WordSpan, float, float] | None]:
    """Fit each word to the stretch of sound it was spoken in. None where there is no sound at all.

    Recognizers add the pause before a word to that word, so a raw start can be half a second early.
    """
    if not words:
        return []
    lo, hi = words[0].start_sample / sr - 0.3, words[-1].end_sample / sr + 0.3
    a, b = max(0, int(lo / HOP_SEC)), min(len(level), int(hi / HOP_SEC) + 1)
    part = level[a:b]
    loud = part > max(QUIET_DB, float(np.percentile(part, 98)) - WITHIN_DB) if len(part) else np.zeros(0, bool)
    islands = [((s + a) * HOP_SEC, (e + a) * HOP_SEC) for s, e in runs(loud, max_gap=int(CLOSURE_SEC / HOP_SEC)) if e - s >= 3]
    chosen = _align([(w.start_sample / sr, w.end_sample / sr) for w in words], islands)
    out: list[tuple[WordSpan, float, float] | None] = []
    for i, (w, k) in enumerate(zip(words, chosen, strict=True)):
        if k is None:
            out.append(None)
            continue
        x, y = islands[k]
        first, last = k not in chosen[:i], k not in chosen[i + 1 :]
        start, end = max(x, w.start_sample / sr), min(y, w.end_sample / sr)
        if first and start - x <= LATE_SEC:
            start = x
        if last and (first or end > y - LATE_SEC):
            end = y
        if not first and out and out[-1]:
            start = max(start, out[-1][2])
        out.append((w, start, max(end, start + 0.02)))
    return out


def _align(words: Sequence[tuple[float, float]], islands: Sequence[tuple[float, float]]) -> list[int | None]:
    """Cheapest in-order match of words to islands of sound, judged by where each word ends.

    Leaving a word out costs 0.6 s of mismatch, and passing over an island 0.1 s.
    """
    n = len(islands)
    cost = np.full(n + 1, np.inf)  # by last island used; index 0 means none yet
    cost[0] = 0
    history = []
    for _, end in words:
        step: list[tuple[float, int, int | None]] = [(cost[j] + 0.6, j, None) for j in range(n + 1)]
        reach = cost - 0.1 * np.arange(n + 1)
        for j in range(1, n + 1):
            x, y = islands[j - 1]
            miss = max(x + 0.05 - end, end - (y + 0.15), 0.0)
            before = int(np.argmin(reach[:j]))
            options = [(cost[j], j), (reach[before] + 0.1 * (j - 1), before)]
            c, came = min(options)
            if c + miss < step[j][0]:
                step[j] = (c + miss, came, j - 1)
        cost = np.array([s[0] for s in step])
        history.append(step)
    out: list[int | None] = []
    j = int(np.argmin(cost))
    for step in reversed(history):
        _, came, used = step[j]
        out.append(used)
        j = came
    return out[::-1]


def hear_speech(audio: AudioBuffer, plugins: Sequence[type[TranscriberPlugin]], ctx: PluginContext, source: Source, language: str | None = None, pool: Pool | None = None) -> Heard:
    """Speech events for `audio`, with samples counted from its first sample."""
    out = Heard()
    x, sr = audio.samples.mean(0), audio.sample_rate
    if len(x) < 0.1 * sr or float(np.max(np.abs(x))) < 1e-3:
        return out
    probability = speech_probability(resample(x, sr, 16000))
    out.voice_spans = voice_spans(x, sr, probability, listen(x, sr))
    if not out.voice_spans:
        return out
    level = _levels(x, sr)
    dropped = 0
    for segment in _transcribe(audio, out.voice_spans, plugins, ctx, language, out, pool or Pool()):
        placed = _place_words(segment.words, level, sr)
        good = []
        for item in placed:
            if item is None:
                dropped += 1
                continue
            _, a, b = item
            heard = probability[int(a / CHUNK_SEC) : int(b / CHUNK_SEC) + 1]
            inside = any(a * sr < end and b * sr > start for start, end in out.voice_spans)
            if inside or (len(heard) and heard.max() > 0.3):
                good.append(item)
            else:
                dropped += 1
        for group in _split_at_pauses(good):
            out.events.append(_event(group, segment, x, sr, source, out.plugin.id if out.plugin else "unknown"))
        if not segment.words and segment.text:
            out.events.append(_event([], segment, x, sr, source, out.plugin.id if out.plugin else "unknown"))
    if dropped:
        out.note("info", "WORDS_DROPPED", f"{dropped} {'word' if dropped == 1 else 'words'} had no voice behind them and were left out")
    out.events.sort(key=lambda e: e.start_sample)
    return out


def retell(e: SpeechEvent, x: np.ndarray, sr: int) -> SpeechEvent:
    """The same sentence after words were added or taken away, with its delivery measured again. `x` is its mono audio."""
    spans = [((w.start_sample - e.start_sample) / sr, (w.end_sample - e.start_sample) / sr) for w in e.words]
    mode, sure = voice_mode(x, sr)
    words = [w.model_copy(update={"emphasis": m}) for w, m in zip(e.words, emphasis(x, sr, spans), strict=True)]
    return e.model_copy(update={"words": words, "voice_mode": mode, "voice_mode_confidence": sure, "prosody": measure_prosody(x, sr, spans)})


Placed = tuple[WordSpan, float, float]


def _split_at_pauses(words: Sequence[Placed]) -> list[list[Placed]]:
    groups: list[list[Placed]] = []
    for w in words:
        if groups and w[1] - groups[-1][-1][2] < NEW_EVENT_SEC:
            groups[-1].append(w)
        else:
            groups.append([w])
    return groups


def _event(words: Sequence[Placed], segment: TranscriptSegment, x: np.ndarray, sr: int, source: Source, plugin_id: str) -> SpeechEvent:
    start = words[0][1] if words else segment.start_sample / sr
    end = max(words[-1][2] if words else segment.end_sample / sr, start + 0.02)
    a, b = int(round(start * sr)), min(len(x), int(round(end * sr)))
    clip = x[a:b]
    spans = [(s - start, e - start) for _, s, e in words]
    stress = emphasis(clip, sr, spans)
    mode, sure = voice_mode(clip, sr)
    text = " ".join(w.text for w, _, _ in words) if words else segment.text
    return SpeechEvent(
        id=event_id("speech", a, text),
        start_sample=a, end_sample=b, start_sec=a / sr, end_sec=b / sr,
        confidence=round(segment.confidence, 3),
        source=plugin_id,
        text=text,
        language=segment.language,
        is_final=segment.is_final,
        voice_mode=mode, voice_mode_confidence=sure,
        speaker_id=segment.speaker_id,
        transcribed_from=source,
        words=[
            Word(
                text=w.text,
                start_sample=int(round(s * sr)), end_sample=min(len(x), int(round(e * sr))),
                start_sec=int(round(s * sr)) / sr, end_sec=min(len(x), int(round(e * sr))) / sr,
                timing=w.timing, confidence=round(w.confidence, 3), emphasis=m,
            )
            for (w, s, e), m in zip(words, stress, strict=True)
        ],
        prosody=measure_prosody(clip, sr, spans),
    )  # fmt: skip
