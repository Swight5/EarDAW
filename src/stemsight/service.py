"""The one API behind the command line, the MCP server and the studio."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stemsight.folders import RENDERS, Folders, project_around
from stemsight.models.weights import Weight, default_cache
from stemsight.plugins import (
    AgentTool,
    ConnectorPlugin,
    ContractViolation,
    ExporterPlugin,
    PluginContext,
    PluginError,
    PluginUnavailable,
    ThemeTokens,
    can_run,
)
from stemsight.plugins.registry import Registry, discover
from stemsight.project import BundleError, ProjectReader, check_target
from stemsight.schema import CaptureSource, CritiqueReport, Diagnostic, Severity
from stemsight.settings import Settings, load, settings_path

if TYPE_CHECKING:
    import numpy as np

    from stemsight.audit.critique import Limits
    from stemsight.engine.offline import Options
    from stemsight.live.session import LiveOptions, LiveSession, Source
    from stemsight.project.follow import Follower
    from stemsight.project.library import ProjectEntry
    from stemsight.render import Render
    from stemsight.render.stream import WavView
    from stemsight.views.packet import Packet
    from stemsight.views.search import Found

Message = dict[str, Any]
Listener = Callable[[Message], None]


class MicrophoneOff(PluginError):
    """The user has not allowed what was asked for. Only a person can change that."""


class SceneService:
    """Analyses recordings, opens and checks projects, and tells listeners what is going on.

    Every message is a plain dictionary with a "type", ready for JSON:
    analysis_started, analysis_progress, analysis_finished and analysis_failed for files, and
    listen_started, revision, audio_gap, voice_command, listen_note, listen_finished and listen_failed for live sound.

    With `folders`, nothing outside them is read or written, whoever asks. A front end for programs always sets them.
    """

    def __init__(self, registry: Registry | None = None, cache_dir: Path | None = None, folders: Folders | None = None):
        self.registry = registry or discover()
        self.cache_dir = cache_dir or default_cache()
        self.folders = folders
        self.problems: list[str] = []  # listeners that failed
        self.session: LiveSession | None = None  # the recording that is running now
        self._listeners: list[Listener] = []

    # -- messages ----------------------------------------------------------------------------------

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Call `listener` with every message from now on. Returns a function that ends the subscription."""
        self._listeners.append(listener)

        def stop() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return stop

    def publish(self, type: str, **what: Any) -> None:
        for listener in list(self._listeners):
            try:
                listener({"type": type, **what})
            except Exception as e:  # a listener must never cost anybody their analysis
                self._listeners.remove(listener)
                self.problems.append(f"a listener failed and was dropped: {type_name(e)}: {e}")

    @contextmanager
    def connected(self, connectors: Sequence[str], config: Mapping[str, object] | None = None) -> Iterator[None]:
        """Run these connector plugins for as long as the block lasts."""
        ctx = self.context(config)
        running: list[ConnectorPlugin] = []
        try:
            for name in connectors:
                plugin = self._ready("connectors", name, ctx)
                running.append(plugin)
                plugin.open(ctx)
                plugin.start(self, ctx)
            yield
        finally:
            for plugin in reversed(running):
                for end in (plugin.stop, plugin.close):
                    try:
                        end()
                    except Exception as e:
                        self.problems.append(f"{plugin.id} did not stop cleanly: {type_name(e)}: {e}")

    # -- plugins -----------------------------------------------------------------------------------

    def context(self, config: Mapping[str, object] | None = None) -> PluginContext:
        return PluginContext("cpu", self.cache_dir, dict(config or {}))

    def _ready(self, kind: str, name: str, ctx: PluginContext) -> Any:
        cls = self.registry.get(kind, name)
        ready = can_run(cls, ctx)
        if not ready.ok:
            raise PluginUnavailable(f"{name}: {ready.reason or 'not available here'}")
        return cls()

    def agent_tools(self, config: Mapping[str, object] | None = None) -> list[AgentTool]:
        """What the installed connectors let agents do. Each tool first checks that its plugin works here."""
        ctx, out = self.context(config), []

        def guarded(cls: type[ConnectorPlugin], tool: AgentTool) -> AgentTool:
            def run(args: Any) -> Any:
                ready = can_run(cls, ctx)
                if not ready.ok:
                    raise PluginUnavailable(ready.reason or f"{cls.id} is not available here")
                return tool.run(args)

            return tool if tool.always else replace(tool, run=run)

        for entry in self.registry.list("connectors"):
            cls: Any = entry.cls
            try:
                out += [guarded(cls, tool) for tool in cls().tools(self, ctx)]
            except Exception as e:  # a broken plugin costs its own tools and nothing else
                self.problems.append(f"{entry.id} has no tools: {type_name(e)}: {e}")
        return out

    # -- projects ----------------------------------------------------------------------------------

    def target_for(self, source: str | Path) -> Path:
        """Where the project of an audio file goes unless something else is said: next to it, or beside the project it is in."""
        name = f"{Path(source).stem}.stemsight"
        if not self.folders:
            return Path.cwd() / name
        from stemsight.project.library import findable

        source = self.folders.existing(source)
        around = project_around(source)
        return findable(self.folders, source.parent) / (f"{around.stem}-{name}" if around else name)

    def existing(self, path: str | Path) -> Path:
        """Where a file is, if it may be used here."""
        return self.folders.existing(path) if self.folders else Path(path)

    def _new(self, path: str | Path) -> Path:
        return self.folders.new(path) if self.folders else Path(path)

    def _project(self, path: str | Path, overwrite: bool, source: str | None = None) -> Path:
        """Where a new project may go. A program can replace only what an analysis of the same file made: a recording is gone for good."""
        target = self.folders.new(path, project_itself=True) if self.folders else Path(path)
        check_target(target, overwrite)
        if self.folders and target.exists():
            made_from = ProjectReader(target).scene.meta.capture_source
            if source is None or made_from.kind != "file" or made_from.name != source:
                raise BundleError(f"{target} was not made from {source or 'a file'}, so it will not be replaced; give one of them another name")
        return target

    def projects(self) -> list[ProjectEntry]:
        """The projects in the allowed folders, the one that changed last first."""
        from stemsight.project.library import projects_in

        return projects_in(self.folders) if self.folders else []

    def project(self, project_id: str | None = None) -> ProjectReader:
        """The project with this ID, or the one that changed last. Of two copies, the newer one."""
        if (now := self.session) and project_id in (None, now.project_id) and not (now.root / "scene.json").is_file():
            raise BundleError("the recording has only just begun; its first results are there after a few seconds")
        there = self.projects()
        for p in there:
            if project_id in (None, p.project_id):
                return self.open(p.path)
        if not there:
            raise BundleError("there is no project yet; analyze a file or record something first")
        some = ", ".join(dict.fromkeys(p.project_id for p in there[:10]))
        raise BundleError(f"there is no project {project_id!r}; the newest ones are {some}")

    def downloads(self, options: Options, live: LiveOptions | None = None) -> list[Weight]:
        """Model files that analysing with these options would download first, or listening, if `live` is given."""
        from stemsight.engine.offline import missing_weights

        out = missing_weights(self._here(options), self.registry)
        if live:
            from stemsight.live.session import live_weights

            out += live_weights(self._here(options), live, self.registry)
        return out

    def needs_nothing(self, options: Options, live: LiveOptions | None = None) -> None:
        """Raise if models are missing. A program may not start downloads: that is for a person, who sees size and license first."""
        from stemsight.models.weights import model_list

        missing = model_list(self.downloads(options, live), self.cache_dir)
        if missing:
            names = ", ".join(f"{m.name} ({m.size / 1e6:.0f} MB, {m.license or 'license not stated'})" for m in missing)
            command = "stemsight setup" + (" --quality deep" if options.quality == "deep" else "") + (" --live" if live else "")
            raise PluginUnavailable(f"this needs models that are not on this computer yet: {names}. Ask the user to run `{command}` in a terminal, or try speech=false and quality=fast")

    def _here(self, options: Options) -> Options:
        return options if options.cache_dir else replace(options, cache_dir=self.cache_dir)

    def analyze(self, source: str | Path, target: str | Path | None = None, options: Options | None = None, overwrite: bool = False) -> ProjectReader:
        """Analyse an audio file and save the result as a project folder."""
        from stemsight.audit.critique import critique
        from stemsight.engine.offline import Options, analyze_audio
        from stemsight.ingest.files import load_audio
        from stemsight.project import save_project

        source, options = self.existing(source), self._here(options or Options())
        target = self._project(target or self.target_for(source), overwrite, source.name)
        self.publish("analysis_started", source=source.name, quality=options.quality)
        try:
            audio = load_audio(source)
            analysis = analyze_audio(
                audio.samples, audio.sample_rate, options, self.registry,
                CaptureSource(kind="file", name=source.name, codec=audio.codec),
                lambda stage, fraction: self.publish("analysis_progress", stage=stage, fraction=round(fraction, 3)),
            )  # fmt: skip
            analysis.scene.diagnostics += [Diagnostic(severity="warning", code="AUDIO_REPAIRED", stage="ingest", message=note) for note in audio.notes]
            self.publish("analysis_progress", stage="checking the mix", fraction=0)
            report = critique(analysis.scene, analysis.mix, analysis.audio)
            self.publish("analysis_progress", stage="saving", fraction=0)
            project = save_project(analysis, target, overwrite, report)
        except BaseException as e:
            self.publish("analysis_failed", source=source.name, error=f"{type_name(e)}: {e}")
            raise
        meta, audit = project.scene.meta, project.scene.residual_audit
        self.publish(
            "analysis_finished", project_id=project.scene.project_id, path=str(project.root), revision_id=meta.revision_id,
            duration_sec=round(meta.duration_sec, 3), bpm=meta.bpm, key=f"{meta.key.tonic} {meta.key.mode}" if meta.key else None,
            residual_pct=audit.residual_pct, event_coverage_pct=audit.event_coverage_pct,
            events={t.name: len(t.events) for t in project.scene.tracks},
        )  # fmt: skip
        return project

    def demo(self, folder: str | Path | None = None) -> ProjectReader:
        """A project to try everything with, made by this program: FOLDER/demo.stemsight, and its sound as FOLDER/demo.wav.

        Doing it again replaces the same demo. Anything else with these names stays, and the demo gets a number.
        """
        from stemsight.audit.critique import critique
        from stemsight.demo import build
        from stemsight.project import save_project
        from stemsight.project.bundle import write_float_wav

        home = Path(folder) if folder else self.folders.home if self.folders else Path.cwd()
        self.publish("analysis_started", source="demo.wav", quality="fast")
        try:
            analysis = build(lambda stage, fraction: self.publish("analysis_progress", stage=stage, fraction=fraction))
            self.publish("analysis_progress", stage="checking the mix", fraction=0)
            report = critique(analysis.scene, analysis.mix, analysis.audio)
            places = ((home / f"{name}.stemsight", home / f"{name}.wav") for name in chain(["demo"], (f"demo-{n}" for n in count(2))))
            target, sound = next((t, s) for t, s in places if self._is_demo(t, analysis.scene.project_id) and self._same_sound(s, analysis.mix))
            target, sound = self._project(target, True, "demo.wav"), self._new(sound)
            self.publish("analysis_progress", stage="saving", fraction=0)
            project = save_project(analysis, target, True, report)
            write_float_wav(sound, analysis.mix, analysis.sample_rate)
        except BaseException as e:
            self.publish("analysis_failed", source="demo.wav", error=f"{type_name(e)}: {e}")
            raise
        s = project.scene
        self.publish(
            "analysis_finished", project_id=s.project_id, path=str(project.root), revision_id=1, duration_sec=round(s.meta.duration_sec, 3), bpm=s.meta.bpm, key="E minor",
            residual_pct=s.residual_audit.residual_pct, event_coverage_pct=s.residual_audit.event_coverage_pct, events={t.name: len(t.events) for t in s.tracks},
        )  # fmt: skip
        return project

    @staticmethod
    def _is_demo(target: Path, project_id: str) -> bool:
        """Whether there is nothing, or this very demo."""
        try:
            return not target.exists() or ProjectReader(target).scene.project_id == project_id
        except (BundleError, OSError):
            return False

    @staticmethod
    def _same_sound(path: Path, mix: np.ndarray) -> bool:
        from stemsight.project.bundle import read_float_wav

        try:
            return not path.exists() or bool((read_float_wav(path)[0] == mix).all())
        except (BundleError, OSError, ValueError, AttributeError):
            return False

    # -- live ----------------------------------------------------------------------------------------

    def _microphone(self, live: LiveOptions, device: str | None) -> Source:
        """The microphone, if its owner allows it for that long."""
        from stemsight.live.microphone import Microphone

        allowed = self.check_microphone(live)
        return Microphone(device or allowed.input)

    @staticmethod
    def settings() -> Settings:
        """The user's settings as they are now."""
        return load()

    def check_microphone(self, live: LiveOptions) -> Settings:
        """Raise unless the user's settings allow a recording like this."""
        allowed, path = load(), settings_path()
        if not allowed.microphone_allowed:
            raise MicrophoneOff(f"the microphone is off. To allow it, set allowed = true under [microphone] in {path}. If that section or the file is not there yet, add these two lines:\n[microphone]\nallowed = true")
        if live.max_minutes is None or live.max_minutes > allowed.max_minutes:
            raise MicrophoneOff(f"recordings may last {allowed.max_minutes:g} minutes at most; its owner can change max_minutes in {path}")
        return allowed

    def listen(
        self,
        target: str | Path | None = None,
        options: Options | None = None,
        live: LiveOptions | None = None,
        source: Source | None = None,
        overwrite: bool = False,
        device: str | None = None,
        entry_point: str = "library",
    ) -> ProjectReader:
        """Record until `self.session.stop()`, a voice command or the time limit, and return the finished project.

        The project at `target` can be opened from the first second on, and is always complete up to that moment.
        Without a `source`, this uses the microphone, which must have been allowed in the user's settings.
        """
        from stemsight.engine.offline import Options
        from stemsight.live.microphone import Microphone
        from stemsight.live.session import LiveOptions, LiveSession

        if self.session:
            raise PluginError("a recording is running already")
        live = live or LiveOptions()
        home = self.folders.home if self.folders else Path.cwd()
        target = self._project(target or home / f"recording-{time.strftime('%Y%m%d-%H%M%S')}.stemsight", overwrite)
        if source is None:
            source = self._microphone(live, device)
        elif isinstance(source, Microphone):
            self.check_microphone(live)
        old = target.with_name(f".{target.name}.{os.getpid()}.old") if target.exists() else None
        if old:
            os.replace(target, old)
        self.session = session = LiveSession(source, target, self._here(options or Options()), live, self.registry, self.publish, entry_point)
        try:
            project = session.run()
        except BaseException:
            if old and not session.recorded:  # nothing new was recorded, so nothing old may be lost
                shutil.rmtree(target, ignore_errors=True)
                os.replace(old, target)
                old = None
            elif not session.recorded:
                shutil.rmtree(target, ignore_errors=True)
            raise
        finally:
            self.session = None
            if old:
                shutil.rmtree(old, ignore_errors=True)
        return project

    def open(self, path: str | Path) -> ProjectReader:
        return ProjectReader(self.existing(path))

    def critique(
        self,
        project: ProjectReader,
        checks: Sequence[str] | None = None,
        bar_start: int | None = None,
        bar_end: int | None = None,
        min_severity: Severity = "info",
        limits: Limits | None = None,
    ) -> CritiqueReport:
        """Mix faults in a project. Uses the saved report, or measures again when there is none or the limits change."""
        from stemsight.audit.critique import critique, narrow

        report = project.critique
        if limits is not None or report is None or report.revision_id != project.scene.meta.revision_id:
            stems = {t.name: project.audio(t.name).samples for t in project.scene.tracks if t.stem_audio_path}
            report = critique(project.scene, project.original().samples, stems, checks, limits)
        return narrow(report, checks, bar_start, bar_end, min_severity)

    # -- for looking and listening ---------------------------------------------------------------------

    def follow(self, project: ProjectReader, revision: int) -> Follower:
        """Everything that changes in this project after `revision`, whoever changes it."""
        from stemsight.project.follow import Follower

        return Follower(self.existing(project.root), revision)

    def search(self, project: ProjectReader, text: str, limit: int = 200) -> Found:
        """What somebody typed in plain words, such as "snare hits in bar 12"."""
        from stemsight.views.search import search

        return search(project.scene, project.critique, text, limit)

    def packet(self, project: ProjectReader, max_tokens: int) -> Packet:
        """What an agent gets to see of this project, in at most so many tokens."""
        from stemsight.views import context_packet

        return context_packet(project.scene, project.critique, max_tokens)

    def overview(self, project: ProjectReader) -> tuple[str, int]:
        """The answer an agent gets from get_scene_overview, as JSON, and about how many tokens it costs."""
        from stemsight.views.records import overview
        from stemsight.views.tokens import estimate

        text = overview(project.scene, project.critique).model_dump_json(indent=2, exclude_none=True)
        return text, estimate(text)

    def sound(self, project: ProjectReader, track: str | None) -> WavView:
        """A track, or the original for None, as a WAV file of which any part can be read."""
        from stemsight.render.stream import WavView

        self.existing(project.root)
        return WavView(project, track)

    def peaks(self, project: ProjectReader, track: str | None, first: int = 0) -> np.ndarray:
        """The outline of a track for drawing it, as (buckets, 2) of 16-bit numbers."""
        from stemsight.render.peaks import peaks

        self.existing(project.root)
        return peaks(project, track, first)

    def theme(self, name: str = "midnight") -> ThemeTokens:
        """The colors of a theme plugin."""
        return self._ready("themes", name, self.context()).tokens()

    # -- new files -------------------------------------------------------------------------------------

    def renders(self, project: ProjectReader) -> Path:
        """The one folder in a project where new sounds may go. It may not exist yet."""
        return self._new(self.existing(project.root) / RENDERS / "x.wav").parent

    def reassemble(
        self,
        project: ProjectReader,
        solo: Sequence[str] | None = None,
        mute: Sequence[str] | None = None,
        bars: tuple[int, int] | None = None,
        seconds: tuple[float, float] | None = None,
        output: str | Path | None = None,
    ) -> Render:
        """Mix some or all tracks into a new WAV file, checked against the original. By default in the project's renders folder."""
        from stemsight import render

        folder = self.renders(project)
        if output is not None and Path(output).suffix.lower() != ".wav":
            raise ValueError("the output must be a .wav file")
        target = self._new(output) if output is not None else None
        return render.write(project, render.plan(project, solo, mute, bars, seconds), target, folder)

    def export(self, project: ProjectReader, exporter: str, dest: str | Path | None = None, config: Mapping[str, object] | None = None) -> list[Path]:
        """Write the project in another format and return the files. By default into a new folder in the project's renders folder."""
        self.existing(project.root)
        if dest is None:
            folder = self.renders(project)
            dest = next(p for n in count(1) if not (p := folder / f"{exporter}{f'-{n}' if n > 1 else ''}").exists())
        ctx, dest = self.context(config), self._new(dest)
        plugin: ExporterPlugin = self._ready("exporters", exporter, ctx)
        dest.mkdir(parents=True, exist_ok=True)
        try:
            plugin.open(ctx)
            files = [Path(f) for f in plugin.export(project, dest, ctx)]
        finally:
            plugin.close()
        if outside := [f for f in files if not f.resolve().is_relative_to(dest.resolve())]:
            raise ContractViolation(f"{exporter} wrote outside {dest}: {', '.join(map(str, outside))}")
        return files


def type_name(e: BaseException) -> str:
    return type(e).__name__
