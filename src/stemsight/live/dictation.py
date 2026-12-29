"""Words while they are being said. A voice detector decides when a recognizer listens at all, because recognizers invent words in silence.

The recognizer hears the current phrase again every half second, as it grows. A word is shown once two such looks agree on it,
and the phrase is final after a short pause. Pass B later replaces all of it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import soxr

from stemsight.models.vad import CHUNK, CHUNK_SEC, KEEP, MIN_PAUSE_SEC, MIN_SPEECH_SEC, RATE, START, Vad
from stemsight.plugins import AudioBuffer
from stemsight.plugins.base import TranscriberStream, TranscriptSegment
from stemsight.schema import SpeechEvent, Word, event_id

LEAD_SEC = 0.35  # sound before the detector was sure, so that the first consonant is not lost
LONGEST_SEC = 20.0
LOOK_SEC = 0.5
FASTEST = 8.0  # words per second; nobody speaks faster, so more than that was invented


@dataclass(frozen=True, slots=True)
class Phrase:
    """The next piece of a phrase. `start` is the 16 kHz sample at which the whole phrase began."""

    start: int
    audio: np.ndarray
    ended: bool
    voiced_sec: float  # of the phrase so far


class Ear:
    """Cuts live audio into phrases, at 16 kHz."""

    def __init__(self, sr: int):
        self._resample = soxr.ResampleStream(sr, RATE, 1, dtype="float32") if sr != RATE else None
        self._vad = Vad()
        self._rest = np.zeros(0, np.float32)  # less than one chunk
        self._lead = np.zeros(0, np.float32)
        self._at = 0  # samples given to the detector so far
        self._start: int | None = None
        self._voiced = self._quiet = 0
        self.heard = np.zeros(0, np.float32)  # what the last call brought, at 16 kHz

    def accept(self, x: np.ndarray, last: bool = False) -> list[Phrase]:
        x = np.asarray(x, np.float32)
        self.heard = x if self._resample is None else np.asarray(self._resample.resample_chunk(x, last=last), np.float32)
        y = np.concatenate([self._rest, self.heard])
        n = len(y) // CHUNK
        self._rest = y[n * CHUNK :]
        out: list[Phrase] = []
        new: list[np.ndarray] = []

        def give(ended: bool) -> None:
            assert self._start is not None
            out.append(Phrase(self._start, np.concatenate(new) if new else np.zeros(0, np.float32), ended, self._voiced * CHUNK_SEC))
            new.clear()

        for i, p in enumerate(self._vad.accept(y[: n * CHUNK])):
            chunk = y[i * CHUNK : (i + 1) * CHUNK]
            if self._start is None:
                if p >= START:
                    self._start = self._at - len(self._lead)
                    new.append(self._lead)
                    self._voiced = self._quiet = 0
                else:
                    self._lead = np.concatenate([self._lead, chunk])[-round(LEAD_SEC * RATE) :]
            if self._start is not None:
                new.append(chunk)
                self._voiced += p >= KEEP
                self._quiet = 0 if p >= KEEP else self._quiet + 1
                if self._quiet * CHUNK_SEC >= MIN_PAUSE_SEC or self._at + CHUNK - self._start >= LONGEST_SEC * RATE:
                    give(True)
                    self._start, self._lead = None, np.zeros(0, np.float32)
            self._at += CHUNK
        if self._start is not None and (new or last):
            give(last)
            if last:
                self._start = None
        return out


def agreed(before: Sequence[str], now: Sequence[str]) -> list[str]:
    """The words at the start on which two looks agree, spelled as in the newer one."""

    def plain(w: str) -> str:
        return re.sub(r"\W", "", w.lower())

    out = []
    for a, b in zip(before, now, strict=False):
        if plain(a) != plain(b):
            break
        out.append(b)
    return out


class Dictation:
    def __init__(self, sr: int, open_stream: Callable[[], TranscriberStream], source: str = "live"):
        self.sr, self.open_stream, self.source = sr, open_stream, source
        self.ear = Ear(sr)
        self.failed: str | None = None
        self._stream: TranscriberStream | None = None
        self._waiting: list[np.ndarray] = []
        self._before: list[str] = []
        self._shown = ""

    def accept(self, x: np.ndarray) -> list[SpeechEvent]:
        """Mono audio that follows on what came before. Returns every phrase that changed."""
        return self.follow(self.ear.accept(x))

    def finish(self) -> list[SpeechEvent]:
        return self.follow(self.ear.accept(np.zeros(0, np.float32), last=True))

    def follow(self, phrases: Iterable[Phrase]) -> list[SpeechEvent]:
        out = []
        for p in phrases:
            self._waiting.append(p.audio)
            due = sum(map(len, self._waiting)) >= LOOK_SEC * RATE
            if self.failed is None and p.voiced_sec >= MIN_SPEECH_SEC and (due or p.ended):
                try:
                    if e := self._look(p):
                        out.append(e)
                except Exception as e:  # third-party code may fail in any way, and the recording goes on
                    self.failed = f"{type(e).__name__}: {e}"
            if p.ended:
                self._end()
        return out

    def _end(self) -> None:
        stream, self._stream = self._stream, None
        self._waiting, self._before, self._shown = [], [], ""
        if stream is not None:
            try:
                stream.close()
            except Exception as e:
                self.failed = self.failed or f"{type(e).__name__}: {e}"

    def _look(self, p: Phrase) -> SpeechEvent | None:
        self._stream = self._stream or self.open_stream()
        new, self._waiting = np.concatenate(self._waiting), []
        segments = self._stream.accept(AudioBuffer(new[None], RATE, p.start))
        if p.ended:
            segments = self._stream.finish()
        words = [w for s in segments for w in s.words]
        if len(words) > max(2.0, FASTEST * p.voiced_sec):
            words = []
        if not p.ended:
            text = [w.text for w in words]
            shown = len(agreed(self._before, text))
            self._before, words = text, words[:shown]
        text = " ".join(w.text for w in words)
        if not words or (text == self._shown and not p.ended):
            return None
        self._shown = text
        return self._event(p, segments, words)

    def _event(self, p: Phrase, segments: Sequence[TranscriptSegment], words: Sequence) -> SpeechEvent:
        def place(k: int) -> tuple[int, float]:
            n = round((p.start + k) * self.sr / RATE)
            return n, n / self.sr

        told = []
        for w in words:
            (a, start), (b, end) = place(w.start_sample), place(w.end_sample)
            told.append(Word(text=w.text, start_sample=a, end_sample=b, start_sec=start, end_sec=end, timing=w.timing, confidence=round(w.confidence, 3)))
        return SpeechEvent(
            id=event_id("draft", "speech", p.start), start_sample=told[0].start_sample, end_sample=told[-1].end_sample,
            start_sec=told[0].start_sec, end_sec=told[-1].end_sec, confidence=round(min(s.confidence for s in segments), 3), source=self.source,
            status="draft", source_pass="A", text=" ".join(w.text for w in told), language=segments[0].language, is_final=p.ended,
            transcribed_from="mix", words=told,
        )  # fmt: skip
