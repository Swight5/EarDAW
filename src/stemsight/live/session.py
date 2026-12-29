"""One recording, from opening the device to the locked project.

    device callback -> ring -> disk thread -> original.wav
                                   |-> Pass A thread: words, commands and quick guesses
                                   `-> Pass B thread: the full analysis, window by window

Both passes read from the file at their own pace. When the recording stops, each works off what is left.

`log.jsonl` inside the project answers four questions afterwards: was sound lost, when and how much; how far was Pass B
behind; how quickly did drafts appear; and why did a voice command do something, or not. It never holds words that were
spoken, and it stays on this computer.
"""

from __future__ import annotations

import gc
import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from stemsight.engine.offline import Options, choose
from stemsight.models.vad import RATE
from stemsight.models.weights import MANIFEST, Weight, default_cache, is_cached, is_offline
from stemsight.plugins import AudioBuffer, PluginContext, PluginError, PluginUnavailable, can_run
from stemsight.plugins.registry import Registry
from stemsight.project import ProjectReader
from stemsight.schema import CaptureSource, Diagnostic, SpeechEvent

from .capture import RING_SEC, Gap, Recorder, Spool
from .commands import WAKE_MODEL, Gate, WakeWord
from .dictation import Dictation
from .draft import STEP_SEC, Drafter
from .finish import describe
from .refine import Planner, Refiner
from .scene import LiveScene, now

SAVE_SEC = 1.0  # drafts reach scene.json this often; Pass B's results at once
SAVE_SHARE = 0.1  # but writing drafts may take no more than this share of the time, however long the project gets
StoppedBy = Literal["user", "voice_command", "time_limit", "device_gone", "disk_full", "error"]


class Source(Protocol):
    name: str
    sample_rate: int
    channels: int

    @property
    def kind(self) -> Any: ...
    def start(self, callback: Callable[[Any, int, Any, Any], None], ended: Callable[[], None]) -> None: ...
    def stop(self) -> None: ...


@dataclass(frozen=True)
class LiveOptions:
    max_minutes: float | None = 30
    drafts: bool = True
    voice_commands: bool = False
    wake_phrase: str = "hey stemsight"
    dictation: str = "moonshine"  # the plugin that writes live words
    ring_sec: float = RING_SEC


class Log:
    """Structured lines, one per event, with a session id on each."""

    def __init__(self, path: Path, **always: Any):
        self._always, self._lock = always, threading.Lock()
        self._file = open(path, "a", encoding="utf-8")

    def __call__(self, event: str, level: Literal["info", "warning", "error"] = "info", **what: Any) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.write(json.dumps({"time": now(), "level": level, "event": event, **self._always, **what}, ensure_ascii=False) + "\n")
                self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


def percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": round(float(p50), 3), "p95": round(float(p95), 3), "max": round(max(values), 3), "n": len(values)}


def live_weights(options: Options, live: LiveOptions, registry: Registry) -> list[Weight]:
    """Model files that only live listening needs and that are not here yet."""
    cache = options.cache_dir or default_cache()
    ctx = PluginContext("cpu", cache)
    needed: list[Weight] = []
    if live.drafts and (options.speech or live.voice_commands):
        for cls in choose(registry, "asr_dictation", None, [live.dictation]):
            if can_run(cls, ctx).ok and options.language in (None, *cls.languages):
                needed += cls.downloads(ctx)
    if live.voice_commands and find_spec("sherpa_onnx") and not is_offline():
        needed.append(MANIFEST[WAKE_MODEL])
    return [w for w in needed if not is_cached(w, cache)]


class LiveSession:
    def __init__(
        self,
        source: Source,
        root: Path,
        options: Options | None = None,
        live: LiveOptions | None = None,
        registry: Registry | None = None,
        publish: Callable[..., None] = lambda type, **what: None,
        entry_point: str = "library",
    ):
        self.source, self.root, self.live, self._publish = source, root, live or LiveOptions(), publish
        self.options = options or Options()
        self.registry = registry or Registry({}, [])
        self.id, self.entry_point = uuid.uuid4().hex[:12], entry_point
        self.project_id = f"live-{self.id}"
        self.refiner: Any = Refiner(self.options, self.registry, lambda stage, fraction: publish("analysis_progress", stage=stage, fraction=round(fraction, 3)))
        self.gate = Gate(self.live.wake_phrase, source.kind)
        self.stopped_by: StoppedBy | None = None
        self.error: BaseException | None = None
        self.recorder: Recorder
        self.scene: LiveScene
        self.wake: WakeWord | None = None
        self.wake_problem: str | None = None
        self._stop = threading.Event()
        self._news = threading.Condition()
        self._arrived = (0, 0.0)  # frames on the disk, and when that was
        self._finished = False
        self._draft_latency: list[float] = []
        self._word_latency: list[float] = []
        self._took: list[float] = []
        self._music: list[tuple[float, float]] = []
        self._words_seen: dict[str, int] = {}
        self._skipped = 0
        self._saved_at, self._rest = 0.0, SAVE_SEC

    # -- control -------------------------------------------------------------------------------------

    def stop(self, by: StoppedBy = "user") -> None:
        """End the recording. What has been recorded is still analysed to the end."""
        self.stopped_by = self.stopped_by or by
        self._stop.set()

    @property
    def recorded(self) -> bool:
        """Whether any sound has reached the disk."""
        return self._arrived[0] > 0

    def arm(self) -> None:
        """The user pressed a key, so the next phrase may be a command."""
        self.gate.arm(self._captured())
        self.log("command_armed", by="key")

    def hold(self, down: bool) -> None:
        """The user pressed a key, or let go of it. What is said in between may be a command."""
        (self.gate.hold if down else self.gate.release)(self._captured())
        if down:
            self.log("command_armed", by="key")

    def _captured(self) -> float:
        """Seconds of sound that the device has heard by now, including what is still on its way."""
        frames, when = self._arrived
        return frames / self.source.sample_rate + (0.0 if self._finished or not when else time.monotonic() - when)

    # -- the whole recording ---------------------------------------------------------------------------

    def run(self) -> ProjectReader:
        """Record until something stops it, work off the rest, and return the locked project."""
        sr = self.source.sample_rate
        self.root.mkdir(parents=True)
        self.log = Log(self.root / "log.jsonl", session_id=self.id, entry_point=self.entry_point)
        spool = Spool(self.root / "original.wav", sr, self.source.channels)
        source = CaptureSource(kind=self.source.kind, name=self.source.name)
        self.scene = LiveScene(self.root, spool, source, self.project_id, self.options.quality)
        limit = None if self.live.max_minutes is None else self.live.max_minutes * 60
        self.recorder = Recorder(spool, self.live.ring_sec, limit, self._on_audio, self._on_gap)
        threads: list[threading.Thread] = []
        try:
            begun = time.monotonic()
            dictation = self._prepare()
            self.tidy()
            self.log("session_started", source=self.source.kind, sample_rate=sr, channels=self.source.channels, quality=self.options.quality, warm_up_sec=round(time.monotonic() - begun, 2), dictation=dictation is not None, wake_phrase=self.wake is not None)  # fmt: skip
            deaf = self.wake_problem or (None if dictation else "no recognizer for live words can be used here") if self.live.voice_commands else None
            self.recorder.start()
            self.source.start(self.recorder.callback, lambda: self.stop("user" if self.source.kind == "file" else "device_gone"))
            # only now, because the device can still refuse
            self._publish("listen_started", path=str(self.root), project_id=self.project_id, device=self.source.name, sample_rate=sr, max_minutes=self.live.max_minutes, no_commands=deaf)
            for name, work in (("drafts", lambda: self._pass_a(dictation)), ("refine", self._pass_b)):
                threads.append(threading.Thread(target=self._guarded, args=(work,), name=f"stemsight-{name}", daemon=True))
                threads[-1].start()
            self._wait()
            self.source.stop()
            self.recorder.stop()
            self._hear_end()
            for t in threads:
                while t.is_alive():
                    t.join(0.2)  # in short steps, so that Ctrl-C still gets through
            if self.error:
                raise self.error
            return self._finish()
        except BaseException as e:
            self.stop("error")
            self.log("session_failed", "error", error=type(e).__name__)
            self._publish("listen_failed", path=str(self.root), error=f"{type(e).__name__}: {e}")
            raise
        finally:
            self.source.stop()
            if not self._finished:
                self.recorder.stop()
                self._hear_end()
            self.refiner.close()
            self.scene.close()
            self.log.close()
            gc.unfreeze()

    def _prepare(self) -> Dictation | None:
        """Load every model before the device opens: loading holds up all threads, for up to 0.2 s at a time."""
        sr = self.source.sample_rate
        self._publish("analysis_progress", stage="loading models", fraction=0)
        self.refiner.warm_up(sr, self.source.channels)
        self._drafter = Drafter(sr, self.registry)
        t = np.arange(4 * sr) / sr
        thumps = np.where((t % 0.5) < 0.05, np.sin(2 * np.pi * 60 * t), 0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        self._drafter.step(lambda a, b: thumps[None, a:b], len(thumps))
        self._drafter = Drafter(sr, self.registry)
        if self.live.voice_commands:
            try:
                self.wake = WakeWord(self.live.wake_phrase, self.options.cache_dir or default_cache())
            except PluginUnavailable as e:  # the Enter key still works
                self.wake_problem = str(e)
                self._note("warning", "NO_WAKE_PHRASE", f"{e}; press Enter before a command instead")
        return self._open_dictation() if (self.options.speech or self.live.voice_commands) and self.live.drafts else None

    def _open_dictation(self) -> Dictation | None:
        ctx = self.refiner.namer.ctx
        ctx = replace(ctx, device="cpu")
        for cls in choose(self.registry, "asr_dictation", None, [self.live.dictation]):
            ready = can_run(cls, ctx)
            if not ready.ok:
                self._note("info", "NO_LIVE_WORDS", f"{cls.id}: {ready.reason}; words appear a few seconds later instead")
                continue
            try:
                plugin = cls()
                plugin.open(ctx)
                stream = plugin.open_stream(ctx, self.options.language)
                stream.accept(AudioBuffer(np.zeros((1, RATE), np.float32), RATE))
                stream.close()
            except PluginError as e:
                self._note("info", "NO_LIVE_WORDS", f"{cls.id}: {e}; words appear a few seconds later instead")
                continue
            return Dictation(self.source.sample_rate, lambda plugin=plugin: plugin.open_stream(ctx, self.options.language), cls.id)
        return None

    def _note(self, severity: Any, code: str, message: str, start: int | None = None, end: int | None = None) -> None:
        self.scene.note(Diagnostic(severity=severity, code=code, stage="live", message=message, start_sample=start, end_sample=end))
        if start is None:
            self._publish("listen_note", code=code, message=message)

    def _wait(self) -> None:
        """Until the user, a command, the time limit or a failure ends the recording."""
        silent = False
        while not self._stop.wait(0.05):
            if self.recorder.limit_reached.is_set():
                self.stop("time_limit")
            elif self.recorder.failed:
                self._note("error", "DISK_FULL", f"recording stopped, because the disk took no more: {self.recorder.failed}")
                self.stop("disk_full")
            elif self.error:
                self.stop("error")
            elif not silent and self.source.kind == "microphone" and 2 <= self._arrived[0] / self.source.sample_rate <= 4:
                silent = True
                if not np.any(self.scene.original.read(0, 2 * self.source.sample_rate)):
                    self._note("warning", "MICROPHONE_SILENT", "the microphone gives nothing but digital silence; on a Mac, allow this terminal under System Settings, Privacy & Security, Microphone")
                    self.log("microphone_silent", "warning")

    def _guarded(self, work: Callable[[], None]) -> None:
        try:
            work()
        except BaseException as e:
            self.error = self.error or e

    # -- news from the disk thread -----------------------------------------------------------------------

    def _on_audio(self, frames: int) -> None:
        with self._news:
            self._arrived = (frames, time.monotonic())
            self._news.notify_all()

    def _on_gap(self, gap: Gap) -> None:
        sr = self.source.sample_rate
        what = {"device": "the sound device delivered too much at once", "buffer_full": "the computer was too busy to take it", "disk": "the disk took no more"}[gap.cause]
        length = f"{1000 * gap.frames / sr:.0f} ms of sound are missing" if gap.exact else "some sound is missing, and the device does not say how much"
        self._note("warning", "AUDIO_LOST", f"{length}, because {what}; silence stands in for it", gap.start_sample, gap.start_sample + gap.frames)
        self.log("audio_gap", "warning", start_sec=round(gap.start_sample / sr, 3), lost_sec=round(gap.frames / sr, 4), cause=gap.cause, exact=gap.exact)
        self._publish("audio_gap", start_sec=round(gap.start_sample / sr, 3), lost_sec=round(gap.frames / sr, 4), cause=gap.cause)

    def _hear_end(self) -> None:
        with self._news:
            self._arrived = (self.scene.original.frames, time.monotonic())
            self._finished = True
            self._news.notify_all()

    def _next(self, wanted: int) -> tuple[int, bool]:
        """Wait until `wanted` frames are there or the recording is over."""
        with self._news:
            self._news.wait_for(lambda: self._arrived[0] >= wanted or self._finished or self.error)
            return self._arrived[0], self._finished or self.error is not None

    def tidy(self) -> None:
        """Collect garbage among the new objects, then set the rest aside, so that no later search has to go through it again.

        Python stops all threads while it searches, the sound device's among them. Left alone, it goes through every event of
        the project each time: measured at half an hour, 100 to 290 ms.
        """
        gc.collect()
        gc.freeze()

    def scene_saved(self) -> None:
        begun = time.monotonic()
        self.scene.save()
        self._saved_at = time.monotonic()
        self._rest = max(SAVE_SEC, (self._saved_at - begun) / SAVE_SHARE)

    def _tell(self, diff: dict[str, Any] | None, now_: bool) -> None:
        if diff:
            self._publish("revision", revision_id=diff["to_revision"], refinement_status=diff["refinement_status"], locked_until_sample=self.scene.locked, changes=diff["changes"])
        if now_ or time.monotonic() - self._saved_at >= self._rest:
            self.scene_saved()

    # -- Pass A --------------------------------------------------------------------------------------------

    def _pass_a(self, dictation: Dictation | None) -> None:
        sr = self.source.sample_rate
        step, at, fed = round(STEP_SEC * sr), 0, 0
        while True:
            heard, finished = self._next(at + step)
            if self.error:
                break
            events: list[Any] = []
            spoken: list[SpeechEvent] = []
            if dictation:  # words need all of the sound, so nothing is skipped here
                x = self.scene.original.read(fed, heard).mean(0)
                fed = heard
                spoken = self._dictate(dictation, x, last=finished)
                events += [("vocals", e) for e in spoken if self.options.speech]
            if self.live.drafts and heard > at:
                if heard - at > 3 * step:  # too late for a guess that Pass B is about to replace anyway
                    self._skipped += (heard - at) // step - 1
                guesses, bpm = self._drafter.step(self.scene.original.read, heard)
                self._music = [*self._music[-60:], (heard / sr, self._drafter.music)]
                fresh = [e for _, e in guesses if e.id not in self.scene.events and e.type == "drum_hit"]
                self._tell(self.scene.draft([*events, *guesses], bpm), False)
                self._draft_latency += [self._captured() - e.start_sec for e in fresh]
            elif events:
                self._tell(self.scene.draft(events), False)
            for e in spoken:
                known = self._words_seen.get(e.id, 0)
                self._word_latency += [self._captured() - w.end_sec for w in e.words[known:]]
                self._words_seen[e.id] = max(known, len(e.words))
                if self.live.voice_commands:
                    self._command(e)
            at = heard
            if finished:
                break
        if dictation and dictation.failed:
            self._note("warning", "LIVE_WORDS_FAILED", f"live words stopped after an error ({dictation.failed}); the final transcript is not affected")

    def _dictate(self, d: Dictation, x: np.ndarray, last: bool) -> list[SpeechEvent]:
        phrases = d.ear.accept(x, last=last)
        for p in phrases:
            if self.wake is None:
                break
            if p.start != getattr(self, "_phrase", None):
                self._phrase, self._phrase_len = p.start, 0
                self.wake.begin()
            for k in range(0, len(p.audio), RATE // 10):
                piece = p.audio[k : k + RATE // 10]
                self._phrase_len += len(piece)
                if self.wake.accept(piece):
                    self.gate.woke((p.start + self._phrase_len) / RATE)
        return d.follow(phrases)

    def _clarity(self, e: SpeechEvent) -> float:
        """How far the voice stands above the background, in dB."""
        sr = self.source.sample_rate
        first = max(0, e.start_sample - 5 * sr)
        x = self.scene.original.read(first, e.end_sample + sr // 2).mean(0)
        hop = sr // 20
        n = len(x) // hop
        if n < 4:
            return 0.0
        level = 10 * np.log10(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-10)
        a = (e.start_sample - first) // hop
        return float(np.percentile(level[a:], 80) - np.percentile(level, 10))

    def _command(self, e: SpeechEvent) -> None:
        music = max((m for t, m in self._music if e.start_sec <= t <= e.end_sec + 2.5), default=0.0)
        clear = self._clarity(e) if e.is_final else 0.0
        c = self.gate.judge(e, music, clear)
        if c is None:
            return
        self.log("voice_command", accepted=c.accepted, action=c.action, by=c.by, reason=c.reason, at_sec=round(c.at_sec, 2), music=round(music, 3), snr_db=round(clear, 1))
        if c.reason == "waiting_for_the_command":
            return
        self._publish("voice_command", accepted=c.accepted, action=c.action, by=c.by, reason=c.reason, at_sec=round(c.at_sec, 2), text=c.text, content_trust="untrusted")
        if c.action == "stop":
            self.stop("voice_command")
        elif c.action == "mark":
            sample = round(c.at_sec * self.source.sample_rate)
            self._note("info", "MARKED", "the user marked this moment by voice", sample, sample)

    # -- Pass B --------------------------------------------------------------------------------------------

    def _pass_b(self) -> None:
        sr = self.source.sample_rate
        plan = self.planner = Planner(sr)
        heard, finished = 0, False
        while not self.error:
            s = plan.next(heard, finished)
            if s is None:
                if finished:
                    break
                heard, finished = self._next(heard + 1)
                continue
            mix = self.scene.original.read(s.start, s.end)
            s = plan.settle(s, mix)
            begun = time.monotonic()
            window = self.refiner(mix, sr, s.start, s.settle, s.last)
            diff = self.scene.refine(window)
            self.scene.device = self.refiner.device
            took = time.monotonic() - begun
            plan.took(took)
            self._took.append(took)
            heard, finished = self._arrived[0], self._finished
            plan.heard = heard
            self.log("window_refined", start_sec=round(s.start / sr, 3), end_sec=round(s.end / sr, 3), locked_sec=round(s.settle[1] / sr, 3), took_sec=round(took, 3), hop_sec=round(plan.hop_sec, 2), behind_sec=round(plan.behind_sec, 2))  # fmt: skip
            self._tell(diff, True)
            del window, mix, diff
            self.tidy()
            if finished and not plan.done:
                self._publish("analysis_progress", stage="working off the rest", fraction=round(plan.settled / heard, 3))

    # -- the end -------------------------------------------------------------------------------------------

    def _finish(self) -> ProjectReader:
        frames = self.scene.original.frames
        if not frames:
            raise PluginError(f"{self.source.name} delivered no sound at all")
        describe(self.scene, self.refiner, lambda stage, fraction: self._publish("analysis_progress", stage=stage, fraction=fraction))
        for text in self.refiner.close():
            self._note("warning", "PLUGIN_CLOSE_FAILED", text)
        self.scene.save()
        self.scene.close()
        project = ProjectReader(self.root)
        problems, test = project.check()
        if problems or not test.passed:
            raise PluginError(f"the finished recording does not add up: {'; '.join(problems)}")
        lost = sum(g.frames for g in self.recorder.gaps)
        facts = {
            "stopped_by": self.stopped_by, "duration_sec": round(frames / self.source.sample_rate, 3), "revisions": self.scene.revision,
            "gaps": len(self.recorder.gaps), "lost_sec": round(lost / self.source.sample_rate, 4),
            "draft_latency_sec": percentiles(self._draft_latency), "word_latency_sec": percentiles(self._word_latency),
            "window_sec": percentiles(self._took), "drafts_skipped": self._skipped, "null_test_peak_error": test.peak_error,
        }  # fmt: skip
        self.log("session_finished", **facts)
        audit = project.scene.residual_audit
        self._publish("listen_finished", path=str(self.root), project_id=project.scene.project_id, residual_pct=audit.residual_pct, event_coverage_pct=audit.event_coverage_pct, **facts)
        return project
