"""Pass B: the full analysis of one 12 s window after the other, a few seconds behind the microphone.

Windows overlap, so that every cut between two of them has sound on both sides. How far a window moves on depends on how long
the last ones took: 6 s apart is best for accuracy, and up to 9 s apart when that is needed to keep up. Whatever is still
waiting stays on the disk and is worked off after the recording ends, so falling behind costs time but never sound.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from stemsight.engine.accounting import balance
from stemsight.engine.events import Clock
from stemsight.engine.naming import Namer
from stemsight.engine.offline import Analyzer, Options, choose, usual_plugins
from stemsight.plugins import AudioBuffer, can_run
from stemsight.plugins.pool import Pool
from stemsight.plugins.registry import Registry
from stemsight.schema import Diagnostic

from .reconcile import quiet_cut
from .scene import Window

WINDOW_SEC = 12.0
HOP_SEC, FAR_SEC = 6.0, 9.0
CONTEXT_SEC = 1.0  # least sound on either side of a cut
SPARE = 1.25  # a hop is this much longer than the work, so that a small delay is made up again


@dataclass(frozen=True, slots=True)
class Stretch:
    """Samples `start` to `end` are analysed, and those in `settle` are decided for good."""

    start: int
    end: int
    settle: tuple[int, int]
    last: bool


class Planner:
    def __init__(self, sr: int):
        self.sr, self.start, self.settled = sr, 0, 0
        self.heard = 0
        self.done = False
        self.hop_sec = HOP_SEC
        self._took: deque[float] = deque(maxlen=5)

    @property
    def behind_sec(self) -> float:
        """How much sound waits for its final analysis."""
        return (self.heard - self.settled) / self.sr

    def took(self, seconds: float) -> None:
        self._took.append(seconds)

    def next(self, heard: int, finished: bool) -> Stretch | None:
        """The next window, or None while there is not enough sound for it. Its cut is set by `settle`."""
        self.heard = heard
        size = round(WINDOW_SEC * self.sr)
        end = self.start + size
        if self.done or not heard:
            return None
        if finished and heard <= end:
            return Stretch(max(0, min(self.start, heard - size)), heard, (self.settled, heard), True)
        return Stretch(self.start, end, (self.settled, end), False) if heard >= end else None

    def settle(self, s: Stretch, mix: np.ndarray) -> Stretch:
        """Choose where this window hands over to the next one, and with that, where the next one begins."""
        if s.last:
            self.done, self.settled = True, s.end
            return s
        waiting = (self.heard - s.end) / self.sr
        need = SPARE * float(np.median(self._took)) if self._took else HOP_SEC
        self.hop_sec = FAR_SEC if waiting > WINDOW_SEC else float(np.clip(need, HOP_SEC, FAR_SEC))
        self.start = s.start + round(self.hop_sec * self.sr)
        context = round(CONTEXT_SEC * self.sr)
        first, last = self.start + context, s.end - context
        self.settled = s.start + quiet_cut(mix, first - s.start, last - s.start, self.sr)
        return replace(s, settle=(s.settle[0], self.settled))


class Refiner:
    """Analyses windows. Models stay open from one to the next, because opening them takes a third of the time."""

    def __init__(self, options: Options, registry: Registry, progress: Callable[[str, float], None] = lambda stage, fraction: None):
        self.options, self.registry, self.progress = options, registry, progress
        self.pool = Pool(keep=True)
        self._namer: Namer | None = None
        self.device = "cpu"

    @property
    def namer(self) -> Namer:
        if self._namer is None:
            blank = Analyzer(np.zeros((1, 1), np.float32), 44100, self.options, self.registry)
            self._namer = Namer(self.registry, blank.ctx)
        return self._namer

    def warm_up(self, sr: int, channels: int) -> None:
        """Open and use every model once. The first use of each can take seconds."""
        n = 3 * sr
        t = np.arange(n) / sr
        x = (0.2 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 60 * t) * ((t % 0.5) < 0.05)).astype(np.float32)
        mix = np.stack([x] * channels)
        self(mix, sr, 0, (0, n), True)
        if self.options.speech:
            ctx = self.namer.ctx
            for cls in choose(self.registry, "asr_dictation", self.options.transcriber, usual_plugins("asr_dictation", self.options)):
                if can_run(cls, ctx).ok:
                    try:
                        with self.pool.use(cls, ctx) as plugin:
                            plugin.transcribe(AudioBuffer(mix, sr), [(0, n)], ctx, self.options.language)
                    except Exception:  # it will fail again in the first window, where it is reported
                        continue
                    return

    def __call__(self, mix: np.ndarray, sr: int, start: int, settle: tuple[int, int], last: bool) -> Window:
        within = (settle[0] - start, settle[1] - start)
        told = len(self.namer.diagnostics)
        a = Analyzer(mix, sr, self.options, self.registry, self.progress, self.pool)
        try:
            a.explore()
            a.settle(self.namer)
            _, audit = a.account(self.namer, within)
        except Exception as e:  # one bad window must not cost the user the recording
            return self._unexplained(mix, sr, start, settle, last, e)
        self.device = a.ctx.device
        beats = a.beats
        nothing = np.zeros(0)
        return Window(
            start=start, mix=mix, settle=settle, last=last, audit=audit,
            lanes={k: (v.role, v.method, v.audio) for k, v in a.lanes.items()},
            events={k: v for k, v in a.events.items() if v},
            beats=beats.beats if beats else nothing, downbeats=beats.downbeats if beats else nothing,
            beat_confidence=beats.confidence if beats else 0.0, chroma=a.chroma,
            transcribed=self.options.speech and not any(d.code == "SPEECH_NOT_TRANSCRIBED" for d in a.diagnostics),
            diagnostics=[*a.diagnostics, *self.namer.diagnostics[told:]], components=a.components,
        )  # fmt: skip

    def _unexplained(self, mix: np.ndarray, sr: int, start: int, settle: tuple[int, int], last: bool, e: Exception) -> Window:
        """Everything in this window stays in the residual, where it is still reported."""
        events: dict = {"residual": []}
        _, audit = balance(mix, {}, events, Clock(sr, mix.shape[1], None), self.namer, within=(settle[0] - start, settle[1] - start))
        what = Diagnostic(
            severity="error", code="WINDOW_FAILED", stage="live", start_sample=settle[0] - start, end_sample=settle[1] - start,
            message=f"this stretch could not be analysed ({type(e).__name__}: {e}); all of its sound is in the residual",
        )  # fmt: skip
        return Window(start=start, mix=mix, settle=settle, last=last, audit=audit, lanes={}, events=events, diagnostics=[what])

    def close(self) -> list[str]:
        if self._namer:
            self._namer.__exit__()
            self._namer = None
        return self.pool.close()
