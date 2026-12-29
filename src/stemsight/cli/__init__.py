"""The `stemsight` program. Results go to standard output; progress, questions and errors go to standard error."""

from __future__ import annotations

import json
import signal
import sys
import threading
import time
import webbrowser
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import fields
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import typer
from typer.core import TyperGroup

import stemsight
from stemsight.models.weights import WeightError, model_list
from stemsight.plugins import KINDS, PluginError, can_run
from stemsight.plugins.registry import PluginNotFound, discover
from stemsight.project import BundleError
from stemsight.service import Message, MicrophoneOff, SceneService
from stemsight.settings import SettingsError, allow_microphone, load, settings_path

if TYPE_CHECKING:
    from stemsight.engine.offline import Options
    from stemsight.live.session import LiveOptions


class Quality(StrEnum):
    fast = "fast"
    deep = "deep"


class Device(StrEnum):
    cpu = "cpu"
    mps = "mps"
    cuda = "cuda"


class Level(StrEnum):
    info = "info"
    warning = "warning"
    error = "error"


class _Commands(TyperGroup):
    """The built-in commands plus those that plugins bring along."""

    def list_commands(self, ctx: Any) -> list[str]:
        return [*super().list_commands(ctx), *(e.cls.name for e in discover().list("commands"))]  # type: ignore[attr-defined]

    def get_command(self, ctx: Any, cmd_name: str) -> Any:
        if own := super().get_command(ctx, cmd_name):
            return own
        entry = next((e for e in discover().list("commands") if e.cls.name == cmd_name), None)  # type: ignore[attr-defined]
        return _plugin_command(entry.cls) if entry else None


def _plugin_command(cls: Any) -> Any:
    sub = typer.Typer(add_completion=False)

    @sub.command(cls.name, help=cls.help, add_help_option=False, context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
    def run(ctx: typer.Context) -> None:
        service = _service()
        with _explained():
            raise typer.Exit(cls().run(ctx.args, service, service.context()))

    return typer.main.get_command(sub)


app = typer.Typer(cls=_Commands, no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False, rich_markup_mode=None)
plugins_app = typer.Typer(no_args_is_help=True, rich_markup_mode=None)
app.add_typer(plugins_app, name="plugin", help="Look at the installed plugins.")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # lyrics come in every script, terminals in every encoding
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    app()


# -- shared parts --------------------------------------------------------------------------------------


def _service() -> SceneService:
    return SceneService()


def _say(text: str = "") -> None:
    typer.echo(text, err=True)


def _fail(text: str, code: int = 1) -> NoReturn:
    _say(f"error: {text}")
    raise typer.Exit(code)


@contextmanager
def _explained(*also: type[Exception]) -> Iterator[None]:
    """Turns failures that people can do something about into one clear line. Anything else is a bug and shows its trace."""
    try:
        yield
    except (BundleError, PluginError, PluginNotFound, SettingsError, WeightError, *also) as e:
        _fail(str(e.args[0]) if e.args else type(e).__name__)


def _json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=1, ensure_ascii=False))


def _bars(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    first, _, last = text.partition("-")
    if not first.isdigit() or (last and not last.isdigit()) or text.endswith("-") or int(last or first) < int(first):
        raise typer.BadParameter(f"{text!r} is not a bar; write it like 5 or 1-8", param_hint="--bars")
    return int(first), int(last or first)


def _pairs(items: Sequence[str], option: str) -> dict[str, str]:
    out = {}
    for item in items:
        key, equals, value = item.partition("=")
        if not equals or not key:
            raise typer.BadParameter(f"{item!r} should look like name=value", param_hint=option)
        out[key] = value
    return out


def _someone_is_there() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


class _Progress:
    """One line that keeps changing in a terminal, or one line per stage anywhere else."""

    def __init__(self) -> None:
        self.live = sys.stderr.isatty()
        self.last = ""

    def __call__(self, message: Message) -> None:
        if message["type"] != "analysis_progress":
            if self.live and self.last:
                typer.echo("\r\033[K", nl=False, err=True)
            return
        stage, percent = message["stage"], round(100 * message["fraction"])
        if self.live:
            typer.echo(f"\r\033[K{stage}{f' {percent}%' if percent else ''}", nl=False, err=True)
        elif stage != self.last:
            _say(f"{stage} ...")
        self.last = stage


WITHOUT = " Without them: --no-speech leaves out the transcript, and --quality fast needs no separation model."


def _allow_downloads(service: SceneService, options: Options, yes: bool, live: LiveOptions | None = None, without: str = WITHOUT) -> None:
    """Nothing is fetched before the user has seen what it is, how big it is and under which license it comes."""
    missing = model_list(service.downloads(options, live), service.cache_dir)
    if not missing:
        return
    _say("This needs models that are not on this computer yet:")
    for m in missing:
        _say(f"  {m.name:<29}{m.size / 1e6:>6.0f} MB   {m.license or 'license not stated'}")
        if m.license is None:
            _say(f"    {m.license_note}")
    if yes:
        return
    if not _someone_is_there():
        _say(f"Run again with --yes to download them.{without}")
        raise typer.Exit(2)
    if not typer.confirm("Download them now?", default=True, err=True):
        _say(without.strip() or "Nothing was downloaded.")
        raise typer.Exit(1)


# -- commands ------------------------------------------------------------------------------------------

Project = Annotated[Path, typer.Argument(help="A .stemsight project folder.")]
AsJson = Annotated[bool, typer.Option("--json", help="Print JSON instead of text.")]
Bars = Annotated[str | None, typer.Option("--bars", metavar="N or N-M", help="Only these bars, such as 5 or 1-8.")]


@app.callback(invoke_without_command=True)
def _main(version: Annotated[bool, typer.Option("--version", help="Show the version.")] = False) -> None:
    """Structured hearing for AI agents: audio in, a project out in which every sound is accounted for."""
    if version:
        typer.echo(f"StemSight {stemsight.__version__}")
        raise typer.Exit


@app.command()
def analyze(
    file: Annotated[Path, typer.Argument(help="An audio file: WAV, FLAC, MP3, M4A, OGG and more.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Project folder to write.  [default: ./<name>.stemsight]", show_default=False)] = None,
    quality: Annotated[Quality, typer.Option("--quality", "-q", help="fast works at once; deep uses neural networks for real stems.")] = Quality.fast,
    language: Annotated[str | None, typer.Option(help="Language of the words, such as en or de.  [default: detected]", show_default=False)] = None,
    speech: Annotated[bool, typer.Option("--speech/--no-speech", help="Write down what is said or sung.")] = True,
    separator: Annotated[str | None, typer.Option(help="Use this separator plugin.")] = None,
    transcriber: Annotated[str | None, typer.Option(help="Use this speech-to-text plugin.")] = None,
    device: Annotated[Device | None, typer.Option(help="Run neural networks here.  [default: the fastest one found]", show_default=False)] = None,
    settings: Annotated[list[str] | None, typer.Option("--set", metavar="NAME=VALUE", help="A setting for the plugins. Can be repeated.")] = None,
    connect: Annotated[list[str] | None, typer.Option(metavar="ID", help="Run this connector plugin during the analysis. Can be repeated.")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Replace a project that already exists.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Download missing models without asking.")] = False,
    as_json: AsJson = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-Q", help="Print nothing but errors.")] = False,
) -> None:
    """Turn a recording into a project.

    Stems, notes, chords, drums, words and other sounds, plus whatever is left over, so that nothing goes missing.
    """
    from stemsight.engine.offline import Options
    from stemsight.ingest.files import AudioFileError
    from stemsight.views import clock, critique_text, headline, track_table

    config = _pairs(settings or [], "--set")
    service, finished = _service(), {}
    target = output or service.target_for(file)
    if target.exists() and not force:
        _fail(f"{target} already exists; add --force to replace it")
    if service.registry.problems and not quiet:
        _say(f"warning: {len(service.registry.problems)} plugin(s) could not be loaded; run `stemsight doctor` to see why")
    options = Options(
        quality=quality.value, speech=speech, language=language, separator=separator, transcriber=transcriber,
        device=device.value if device else None, config=config,
    )  # fmt: skip
    if not quiet:
        service.subscribe(_Progress())
    service.subscribe(lambda m: finished.update(m) if m["type"] == "analysis_finished" else None)
    begun = time.monotonic()
    with _explained(AudioFileError):
        _allow_downloads(service, options, yes)
        with service.connected(connect or [], config):
            project = service.analyze(file, target, options, force)
    for problem in service.problems:
        _say(f"warning: {problem}")
    scene, report = project.scene, project.critique
    assert report is not None
    if as_json:
        finished.pop("type")
        _json({**finished, "critique": report.model_dump(mode="json"), "diagnostics": [d.model_dump(mode="json") for d in scene.diagnostics]})
        return
    if quiet:
        return
    meta = scene.meta
    facts = [file.name, clock(meta.duration_sec)]
    facts += [f"{meta.integrated_lufs:.1f} LUFS"] if meta.integrated_lufs is not None else []
    facts += [f"true peak {meta.true_peak_dbtp:.1f} dBTP"] if meta.true_peak_dbtp is not None else []
    facts += [f"{quality.value} analysis in {time.monotonic() - begun:.0f} s"]
    typer.echo(f"{headline(scene)}\n{' · '.join(facts)}\n\n{track_table(scene)}\n\n{critique_text(report)}\n")
    for d in scene.diagnostics:
        typer.echo(f"{'note' if d.severity == 'info' else d.severity}: {d.message}")
    shown = f'"{target}"' if " " in str(target) else target
    typer.echo(f"Saved in {target}\nSee it bar by bar with: stemsight show {shown}")
    if quality is Quality.fast:
        typer.echo("For real stems and better notes, analyze with: --quality deep")


class _Watch:
    """Shows a recording while it runs: one line that keeps changing, and a line of its own for whatever matters later."""

    def __init__(self) -> None:
        self.live = sys.stderr.isatty()
        self.said = ""
        self.started = 0.0
        self.recording = False

    def _line(self, text: str) -> None:
        _say(f"\r\033[K{text}" if self.live else text)

    def __call__(self, m: Message) -> None:
        kind = m["type"]
        if kind == "listen_started":
            self.started, self.recording = time.monotonic(), True
            limit = f", for {m['max_minutes']:g} min at most" if m["max_minutes"] else ""
            self._line(f"Listening to {m['device']}{limit}. Press Ctrl-C to stop.")
        elif kind == "audio_gap":
            self._line(f"warning: {1000 * m['lost_sec']:.0f} ms of sound were lost at {m['start_sec']:.1f} s ({m['cause']})")
        elif kind == "listen_note":
            self._line(f"note: {m['message']}")
        elif kind == "voice_command":
            self._line(f"voice command: {m['action']}" if m["accepted"] else f"voice command ignored: {m['reason'].replace('_', ' ')}")
        elif self.live and kind == "revision" and self.recording:
            for c in m["changes"]:
                after = c["after"] or {}
                if c["op"] in ("add", "update") and "words" in after:
                    self.said = " ".join(w["text"] for w in after["words"])
            typer.echo(f"\r\033[K{time.monotonic() - self.started:5.0f} s  {self.said[-60:]}", nl=False, err=True)
        elif kind == "analysis_progress" and m["stage"] in ("loading models", "working off the rest", "checking the mix"):
            self.recording = False
            self._line(f"{m['stage']} ..." + (f" {100 * m['fraction']:.0f}%" if m["fraction"] else ""))


def _ask_for_microphone() -> None:
    """A person has to say yes once. --yes does not count, because a program can pass it."""
    if load().microphone_allowed or not _someone_is_there():
        return
    _say(f"StemSight has never used the microphone here. Recordings stay on this computer. Your answer is kept in {settings_path()}.")
    if not typer.confirm("Allow it to record from the microphone from now on?", default=False, err=True):
        raise typer.Exit(1)
    allow_microphone()


@contextmanager
def _ctrl_c_stops(service: SceneService) -> Iterator[None]:
    """The first Ctrl-C ends the recording, which is then analysed to the end. The second one quits."""

    def stop(*_: object) -> None:
        if service.session and service.session.stopped_by is None and service.session.recorded:
            service.session.stop("user")
        else:
            raise KeyboardInterrupt

    before = signal.signal(signal.SIGINT, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def _enter_arms(service: SceneService) -> None:
    for _ in sys.stdin:
        if service.session:
            service.session.arm()


@app.command()
def listen(
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Project folder to write.  [default: ./recording-<time>.stemsight]", show_default=False)] = None,
    quality: Annotated[Quality, typer.Option("--quality", "-q", help="How Pass B analyses: fast, or deep with neural networks.")] = Quality.fast,
    minutes: Annotated[float | None, typer.Option(min=0.01, help="Stop after this long.  [default: max_minutes in the settings, 30]", show_default=False)] = None,
    input: Annotated[str | None, typer.Option(metavar="NAME", help="Record from this device.  [default: the system's microphone]", show_default=False)] = None,
    language: Annotated[str | None, typer.Option(help="Language of the words, such as en or de.  [default: detected]", show_default=False)] = None,
    speech: Annotated[bool, typer.Option("--speech/--no-speech", help="Write down what is said or sung.")] = True,
    voice_commands: Annotated[bool, typer.Option("--voice-commands", help="Obey \"stop listening\" and \"mark this\" after the wake phrase or the Enter key.")] = False,
    wake_phrase: Annotated[str | None, typer.Option(metavar="WORDS", help="English words to say first.  [default: hey stemsight]", show_default=False)] = None,
    simulate: Annotated[Path | None, typer.Option(metavar="FILE", help="Play this audio file into the live path instead of using a microphone.")] = None,
    settings: Annotated[list[str] | None, typer.Option("--set", metavar="NAME=VALUE", help="A setting for the plugins. Can be repeated.")] = None,
    connect: Annotated[list[str] | None, typer.Option(metavar="ID", help="Run this connector plugin meanwhile. Can be repeated.")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Replace a project that already exists.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Download missing models without asking.")] = False,
    as_json: AsJson = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-Q", help="Print nothing but errors.")] = False,
) -> None:
    """Record from the microphone into a project that grows while you listen.

    Quick guesses appear at once and are replaced by the full analysis a few seconds later. Nothing leaves this computer.
    """
    from stemsight.engine.offline import Options
    from stemsight.ingest.files import AudioFileError, load_audio
    from stemsight.live.session import LiveOptions
    from stemsight.live.simulate import Simulated
    from stemsight.views import clock, headline, track_table

    config, finished = _pairs(settings or [], "--set"), {}
    service = _service()
    if not quiet:
        service.subscribe(_Watch())
    service.subscribe(lambda m: finished.update(m) if m["type"] == "listen_finished" else None)
    options = Options(quality=quality.value, speech=speech, language=language, config=config)
    with _explained(AudioFileError):
        mine, source = load(), None
        if simulate:
            audio = load_audio(simulate)
            source = Simulated(audio.samples, audio.sample_rate, name=simulate.name)
        else:
            _ask_for_microphone()
            mine = load()
        live = LiveOptions(max_minutes=minutes or (None if simulate else mine.max_minutes), voice_commands=voice_commands, wake_phrase=wake_phrase or mine.wake_phrase)
        if not simulate and not mine.microphone_allowed:
            try:
                service.check_microphone(live)
            except MicrophoneOff as e:
                _fail(str(e), 2)
        _allow_downloads(service, options, yes, live)
        if voice_commands and sys.stdin.isatty():
            threading.Thread(target=_enter_arms, args=(service,), daemon=True).start()
        with service.connected(connect or [], config), _ctrl_c_stops(service):
            project = service.listen(output, options, live, source, force, input, "cli")
    for problem in service.problems:
        _say(f"warning: {problem}")
    if as_json:
        finished.pop("type")
        _json({**finished, "diagnostics": [d.model_dump(mode="json") for d in project.scene.diagnostics]})
        return
    if quiet:
        return
    lost = f"{finished['gaps']} gaps, {finished['lost_sec']:.2f} s of sound lost" if finished["gaps"] else "no sound was lost"
    facts = [clock(finished["duration_sec"]), lost, f"{finished['revisions']} revisions"]
    if finished["draft_latency_sec"]:
        facts.append(f"guesses after {finished['draft_latency_sec']['p50']:.1f} s")
    typer.echo(f"{headline(project.scene)}\n{' · '.join(facts)}\n\n{track_table(project.scene)}\n")
    for d in project.scene.diagnostics:
        typer.echo(f"{'note' if d.severity == 'info' else d.severity}: {d.message}")
    root = project.root
    shown = f'"{root}"' if " " in str(root) else root
    typer.echo(f"Saved in {root}\nSee it bar by bar with: stemsight show {shown}")


@app.command()
def show(
    project: Project,
    bars: Bars = None,
    track: Annotated[list[str] | None, typer.Option(metavar="NAME", help="Only this track. Can be repeated.")] = None,
    as_json: AsJson = False,
) -> None:
    """Print a project bar by bar.

    Chords, drum patterns, notes, words and other sounds, short enough for an agent to read in one go.
    """
    from stemsight.views import compact, select

    span = _bars(bars)
    with _explained(KeyError, ValueError):
        scene = _service().open(project).scene
        if not as_json:
            typer.echo(compact(scene, span, track))
            return
        found = select(scene, track, span)
    _json({
        "project_id": scene.project_id,
        "meta": scene.meta.model_dump(mode="json"),
        "tracks": [{"name": t.name, "role": t.role, "events": [e.model_dump(mode="json") for e in found[t.name]]} for t in scene.tracks if t.name in found],
    })  # fmt: skip


@app.command()
def critique(
    project: Project,
    check: Annotated[list[str] | None, typer.Option(metavar="NAME", help="Only this check. Can be repeated.")] = None,
    bars: Bars = None,
    min_severity: Annotated[Level, typer.Option(help="Leave out anything milder.")] = Level.info,
    limit: Annotated[list[str] | None, typer.Option(metavar="NAME=VALUE", help="Change a threshold, such as hum_db=20. Can be repeated.")] = None,
    as_json: AsJson = False,
) -> None:
    """List the mix faults in a project.

    Clipping, true peaks, kick and bass masking, hum, phase, tempo drift and buried vocals.
    """
    from stemsight.audit.critique import Limits
    from stemsight.views import critique_text

    span, limits = _bars(bars) or (None, None), None
    if limit:
        known = {f.name: type(getattr(Limits(), f.name)) for f in fields(Limits)}
        given = _pairs(limit, "--limit")
        if unknown := [k for k in given if k not in known]:
            raise typer.BadParameter(f"unknown limit {', '.join(unknown)}; choose from {', '.join(known)}", param_hint="--limit")
        try:
            limits = Limits(**{k: known[k](v) for k, v in given.items()})
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="--limit") from e
    with _explained(ValueError):
        service = _service()
        report = service.critique(service.open(project), check, *span, min_severity.value, limits)
    _json(report.model_dump(mode="json")) if as_json else typer.echo(critique_text(report))


@app.command()
def export(
    project: Project,
    output: Annotated[Path, typer.Option("--output", "-o", help="Folder to write to.")] = Path("export"),
    format: Annotated[str, typer.Option(metavar="ID", help="The exporter plugin to use.")] = "midi_bundle",
    settings: Annotated[list[str] | None, typer.Option("--set", metavar="NAME=VALUE", help="A setting for the exporter. Can be repeated.")] = None,
) -> None:
    """Write a project in another format and list the files."""
    with _explained():
        service = _service()
        for path in service.export(service.open(project), format, output, _pairs(settings or [], "--set")):
            typer.echo(path)


@app.command()
def mcp(
    allow: Annotated[list[Path] | None, typer.Option(metavar="FOLDER", help="Let the agent use this folder. Can be repeated.  [default: folders in the settings, else ~/StemSight]", show_default=False)] = None,
    settings: Annotated[list[str] | None, typer.Option("--set", metavar="NAME=VALUE", help="A setting for the plugins. Can be repeated.")] = None,
) -> None:
    """Serve an AI agent over the Model Context Protocol, on standard input and output.

    The agent reads and writes only in the allowed folders, and can use the microphone only if you allowed that yourself.
    """
    from stemsight.folders import allowed
    from stemsight.mcp.server import run

    with _explained():
        run(allowed([f.expanduser().absolute() for f in allow or []], load().folders), _pairs(settings or [], "--set"))


@app.command()
def demo(
    output: Annotated[Path | None, typer.Option("--output", "-o", metavar="FOLDER", help="Folder to write to.  [default: the first folder in the settings, else ~/StemSight]", show_default=False)] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-Q", help="Print nothing but errors.")] = False,
) -> None:
    """Make a project to try everything with: a song of 55 seconds that StemSight plays itself.

    It has drums, bass, chords, a melody, sound effects, a voice, a sound that nothing explains, and one planted fault in the mix.
    """
    from stemsight.folders import allowed
    from stemsight.views import clock, headline, track_table

    with _explained():
        if output:
            output.mkdir(parents=True, exist_ok=True)
        folders = allowed([output.expanduser().absolute()] if output else [], load().folders)
        service = SceneService(folders=folders)
        if not quiet:
            service.subscribe(_Watch())
        project = service.demo()
    if quiet:
        return
    faults = "\n".join(f"{f.check}, bars {f.bar_start}-{f.bar_end}: {f.summary}" for f in (project.critique.findings if project.critique else []))
    typer.echo(f"{headline(project.scene)}\n\n{track_table(project.scene)}\n\nThe planted fault, as the mix check sees it:\n{faults}\n")
    command = "stemsight ui" + (f' --allow "{folders.home}"' if output else "")
    typer.echo(f"Saved in {project.root} ({clock(project.scene.meta.duration_sec)})\nLook at it and listen to it with: {command}")


@app.command()
def ui(
    allow: Annotated[list[Path] | None, typer.Option(metavar="FOLDER", help="Show the projects in this folder. Can be repeated.  [default: folders in the settings, else ~/StemSight]", show_default=False)] = None,
    port: Annotated[int | None, typer.Option(min=0, max=65535, help="Port on this computer.  [default: 8420, or a free one if that is taken]", show_default=False)] = None,
    simulate: Annotated[Path | None, typer.Option(metavar="FILE", help="Play this audio file when you press L, instead of using a microphone.")] = None,
    theme: Annotated[str, typer.Option(metavar="ID", help="The theme plugin that gives the colors.")] = "midnight",
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Open the page in your browser.")] = True,
) -> None:
    """Open the studio in your browser: see, hear and search everything that was heard.

    It runs on this computer only, and stops with Ctrl-C.
    """
    from stemsight.folders import allowed
    from stemsight.ingest.files import AudioFileError, load_audio
    from stemsight.live.simulate import Simulated
    from stemsight.studio.server import PORT, Studio

    with _explained(AudioFileError):
        service, source = SceneService(folders=allowed([f.expanduser().absolute() for f in allow or []], load().folders)), None
        if simulate:
            audio, name = load_audio(simulate), simulate.name
            source = lambda: Simulated(audio.samples, audio.sample_rate, name=name)  # noqa: E731
        try:
            studio = Studio(service, PORT if port is None else port, source, theme)
        except OSError as e:
            if port is not None:
                _fail(f"port {port} cannot be used: {e.strerror}")
            studio = Studio(service, 0, source, theme)
        typer.echo(f"The studio is at {studio.url}\nIt shows the projects in {', '.join(str(f) for f in service.folders.roots) if service.folders else ''}. Stop it with Ctrl-C.")
        if open_browser:
            threading.Timer(0.5, lambda: webbrowser.open(studio.url)).start()
        with suppress(KeyboardInterrupt):
            studio.serve()


@app.command()
def setup(
    quality: Annotated[Quality, typer.Option("--quality", "-q", help="deep also fetches the models that separate stems and find beats.")] = Quality.fast,
    live: Annotated[bool, typer.Option("--live", help="Also fetch the models for quick words and the wake phrase.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Download without asking.")] = False,
) -> None:
    """Download models now, so that agents and the studio can use them.

    Shows every file with its size and license first. Programs can never start a download themselves.
    """
    from stemsight.engine.offline import Options
    from stemsight.live.session import LiveOptions
    from stemsight.models.weights import fetch

    service, options = _service(), Options(quality=quality.value)
    with _explained():
        listening = LiveOptions(voice_commands=True) if live else None
        wanted = service.downloads(options, listening)
        _allow_downloads(service, options, yes, listening, without="")
        show = _Progress()
        for w in wanted:
            fetch(w, service.cache_dir, progress=lambda f, w=w: show({"type": "analysis_progress", "stage": f"downloading {w.name}", "fraction": f}))
        show({"type": "done"})
    if not any(can_run(e.cls, service.context()).ok for e in service.registry.list("asr_dictation")):
        _say("note: no speech recognizer is installed, so there will be no words. See: stemsight doctor")
    typer.echo("Everything is here.")


@app.command()
def verify(project: Project) -> None:
    """Check that all tracks still add up to the original.

    Reads every file from disk again and compares the sum of all tracks with the original recording.
    """
    with _explained():
        opened = _service().open(project)
        problems, test = opened.check()
    if problems:
        _fail("; ".join(problems))
    n = sum(t.stem_audio_path is not None for t in opened.scene.tracks) - 1
    typer.echo(f"ok: {n} track{'s' * (n != 1)} and the residual add up to the original; the largest error is {test.peak_error:.1e} (allowed {test.tolerance:.1e})")


@plugins_app.command("list")
def plugin_list(kind: Annotated[str | None, typer.Option(metavar="KIND", help=f"One of: {', '.join(KINDS)}.")] = None) -> None:
    """List every plugin and whether it works on this computer."""
    if kind is not None and kind not in KINDS:
        raise typer.BadParameter(f"unknown kind {kind!r}; choose from {', '.join(KINDS)}", param_hint="--kind")
    service = _service()
    ctx = service.context()
    rows = [("KIND", "ID", "VERSION", "LICENSE", "STATE", "WHAT IT DOES")]
    for e in service.registry.list(kind):
        ready = can_run(e.cls, ctx)
        rows.append((e.kind, e.id, e.version, e.license, "ready" if ready.ok else "missing", e.summary if ready.ok else ready.reason or ""))
    widths = [max(len(r[i]) for r in rows) for i in range(5)]
    for r in rows:
        typer.echo("  ".join([*(f"{c:<{w}}" for c, w in zip(r, widths, strict=False)), r[5]]))
    for p in service.registry.problems:
        _say(f"problem: {p.location}: {p.message}")
