"""Runs the copy of Earshot that the user installed, as a program of its own. StemSight contains none of its code.

Earshot is made by Leon Lin (@Leonxlnx), MIT license: https://github.com/Leonxlnx/earshot

Only three of its commands are ever used, always offline and without the user's API keys. Its `llm` command, which
uploads audio, is not among them. Whatever it makes goes to `renders/`, never among the captured stems.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from stemsight.plugins import AgentTool, Availability, ConnectorPlugin, PluginError, PluginUnavailable
from stemsight.views.untrusted import plain

HOME = "https://github.com/Leonxlnx/earshot"
CREDIT = f"Earshot by Leon Lin (@Leonxlnx), MIT license, {HOME}"
INSTALL = f'Install it yourself with: uv tool install "earshot[listen] @ git+{HOME}" (the package called earshot on PyPI is another project)'
PATIENCE = {"doctor": 60, "realness": 240, "make": 120}  # seconds, and the only commands that can run
LONGEST = 300  # seconds of sound to judge at once
# What Earshot may see of the environment. API keys are left out on purpose.
SEEN = (
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "HF_HOME", "HF_HUB_CACHE", "EARSHOT_HOME", "EARSHOT_THREADS",
    "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PATHEXT",
)  # fmt: skip
OFFLINE = {"EARSHOT_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

_reports = {}  # (path, time of change) -> (when, report)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StatusArgs(_Strict):
    pass


class Status(_Strict):
    installed: bool
    version: str | None = None
    can_make_sounds: bool = False
    can_judge: bool = False
    missing: str | None = None
    how_to_install: str | None = None
    notes: list[str] = []
    credit: str = CREDIT


class RealnessArgs(_Strict):
    project_id: str | None = Field(None, max_length=200, description="Which project. Without it, the newest one.")
    track: str | None = Field(None, max_length=64, description="One track, such as sfx_foley. Without it, the original mix.")
    start_sec: float = Field(0, ge=0, description="Where to begin.")
    end_sec: float | None = Field(None, gt=0, description=f"Where to stop, at most {LONGEST} s later.")


class Realness(_Strict):
    project_id: str
    track: str | None = None
    start_sec: float
    end_sec: float
    verdict: str
    p_real: float | None = Field(None, description="Probability that this is a real recording or a professional production, not synthesized by code.")
    why: str
    evidence: list[str]
    note: str
    warning: str | None = None
    credit: str = CREDIT


class RenderArgs(_Strict):
    description: str = Field(min_length=2, max_length=400, description='What it should sound like, in plain words: "a heavy wooden door slams".')
    project_id: str | None = Field(None, max_length=200, description="Which project's renders folder gets the files. Without it, the newest one.")
    seconds: float | None = Field(None, gt=0, le=120, description="Length, where the sound allows a choice.")
    takes: int = Field(1, ge=1, le=8, description="How many different takes to make.")
    seed: int = Field(0, ge=0, le=2**31, description="The same words and seed always give the same sound.")
    sound: str | None = Field(None, pattern=r"^[a-z0-9_]+/[a-z0-9_]+$", description="A design by its exact ID, for example one of the alternatives of an earlier answer.")


class Rendered(_Strict):
    project_id: str
    files: list[str] = Field(description="Paths inside the project folder.")
    folder: str
    sound: str
    summary: str
    alternatives: list[str]
    warning: str = "These sounds were made by a program. They are not part of the recording, and its audit does not count them."
    credit: str = CREDIT


def find(ctx):
    """Where the program is. A copy in the current folder does not count: anybody could have put it there."""
    if own := ctx.config.get("earshot_path"):
        return Path(str(own)).expanduser() if Path(str(own)).expanduser().is_file() else None
    name = "earshot.exe" if os.name == "nt" else "earshot"
    for path in (shutil.which("earshot"), Path.home() / ".local" / "bin" / name, Path(sys.executable).parent / name):
        path = Path(path) if path else None
        if path and path.is_absolute() and path.is_file() and path.parent != Path.cwd():
            return path
    return None


def run(program, args, limit):
    """One command, without a shell, without our input, offline. Returns (exit code, output, errors)."""
    if args[0] not in PATIENCE:
        raise PluginError(f"StemSight never runs `earshot {args[0]}`")
    env = {k: os.environ[k] for k in SEEN if k in os.environ} | OFFLINE
    with tempfile.TemporaryDirectory(prefix="stemsight-") as folder:
        try:
            done = subprocess.run([str(program), *args], stdin=subprocess.DEVNULL, capture_output=True, timeout=limit, env=env, cwd=folder)
        except subprocess.TimeoutExpired:
            raise PluginError(f"earshot {args[0]} did not finish within {limit} s and was stopped") from None
        except OSError as e:
            raise PluginUnavailable(f"{program} cannot be started: {e}") from e
    return done.returncode, done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")


def ask(program, args):
    """The JSON answer of a command, or its own explanation of what went wrong."""
    code, out, err = run(program, args, PATIENCE[args[0]])
    try:
        answer = json.loads(out)
    except (json.JSONDecodeError, RecursionError):
        answer = None
    if not isinstance(answer, dict) or (code and args[0] != "doctor"):
        last = next((line for line in reversed((err or out).splitlines()) if line.strip()), f"it ended with code {code}")
        raise PluginError(plain(re.sub(r"^earshot \w+: error: ", "Earshot says: ", last), 400))
    return answer


def doctor(program):
    """What Earshot says about itself, remembered for half a minute. None if this is not Earshot."""
    key = (str(program), program.stat().st_mtime_ns)
    when, report = _reports.get(key, (float("-inf"), None))
    if time.monotonic() - when > 30:
        try:
            report = ask(program, ["doctor", "--json"])
        except PluginError:
            report = None
        if report and not (isinstance(report.get("earshot"), str) and isinstance(report.get("bank"), dict) and "clap_model" in report):
            report = None
        _reports[key] = (time.monotonic(), report)
    return report


def judging(report):
    """What is missing before it can judge sounds, or None."""
    if not (report.get("extras") or {}).get("listen"):
        return f'Earshot is installed without its listening part. Add it with: uv tool install "earshot[listen] @ git+{HOME}"'
    if not (report.get("models_cached") or {}).get(report["clap_model"]):
        return "Earshot has not fetched its models yet (about 1.1 GB). To do that yourself, run: earshot doctor --fetch"
    return None


def texts(values, most, limit=300):
    return [plain(str(v), limit) for v in values[:most]] if isinstance(values, list) else []


class EarshotBridge(ConnectorPlugin):
    id = "earshot_bridge"
    version = "1.0.0"
    license = "MIT"

    @classmethod
    def availability(cls, ctx):
        program = find(ctx)
        if program is None:
            return Availability(False, f"Earshot is not installed. {INSTALL}")
        if doctor(program) is None:
            return Availability(False, f"{program} is another program with the same name. {INSTALL}")
        return Availability(True)

    def start(self, service, ctx):
        pass

    def stop(self):
        pass

    def tools(self, service, ctx):
        return (
            AgentTool(
                "earshot_status", "Is Earshot here?",
                "Whether the user has installed Earshot by @Leonxlnx, and what it can do here: make sound effects, and judge how real a sound is.",
                StatusArgs, Status, lambda args: self.status(ctx), always=True,
            ),
            AgentTool(
                "earshot_realness", "Judge how real it sounds",
                "Earshot's judgement of whether a sound is a real recording or synthesized by code, for the mix or one track of a project. "
                "Tracks were separated from a mix, which leaves artifacts, so their scores are less reliable.",
                RealnessArgs, Realness, lambda args: self.realness(service, ctx, args),
            ),
            AgentTool(
                "earshot_render_sfx", "Make a sound effect",
                "Makes a new sound effect from a description with Earshot and saves it as WAV in the project's renders folder. It never touches the captured tracks.",
                RenderArgs, Rendered, lambda args: self.render(service, ctx, args), writes=True,
            ),
        )  # fmt: skip

    def _ready(self, ctx):
        ready = self.availability(ctx)
        if not ready.ok:
            raise PluginUnavailable(ready.reason)
        program = find(ctx)
        return program, doctor(program)

    def status(self, ctx):
        try:
            _, report = self._ready(ctx)
        except PluginUnavailable as e:
            return Status(installed=False, missing=str(e), how_to_install=INSTALL)
        missing = judging(report)
        return Status(
            installed=True, version=plain(report["earshot"], 40), can_make_sounds=not report["bank"].get("error"), can_judge=missing is None,
            missing=missing, notes=texts([*(report.get("problems") or []), *(report.get("notes") or [])], 6),
        )  # fmt: skip

    def realness(self, service, ctx, args):
        from stemsight.live.capture import Spool

        program, report = self._ready(ctx)
        if missing := judging(report):
            raise PluginUnavailable(missing)
        project = service.project(args.project_id)
        meta = project.scene.meta
        end = min(args.end_sec if args.end_sec is not None else meta.duration_sec, meta.duration_sec)
        if not args.start_sec < end:
            raise ValueError(f"the recording is {meta.duration_sec:.1f} s long, and end_sec must be after start_sec")
        if end - args.start_sec > LONGEST:
            raise ValueError(f"choose at most {LONGEST} s with start_sec and end_sec")
        x = project.part(args.track, round(args.start_sec * meta.sample_rate), round(end * meta.sample_rate))
        with tempfile.TemporaryDirectory(prefix="stemsight-") as folder:
            copy = Path(folder) / "sound.wav"
            with Spool(copy, meta.sample_rate, x.shape[0]) as out:
                out.append(x)
            answer = ask(program, ["realness", str(copy), "--json"])
        p = answer.get("p_real")
        warning = None
        if args.track:
            audit = next((a for a in project.scene.residual_audit.per_track if a.track == args.track), None)
            bleed = f" About {audit.bleed_pct:.0f}% of it is bleed from other tracks." if audit and audit.bleed_pct else ""
            warning = f"This track was separated from a mix.{bleed} The artifacts of separation can make a real sound look synthesized. Judge the original mix too."
        return Realness(
            project_id=project.scene.project_id, track=args.track, start_sec=args.start_sec, end_sec=round(end, 3),
            verdict=plain(str(answer.get("verdict")), 60), p_real=p if isinstance(p, int | float) and 0 <= p <= 1 else None,
            why=plain(str(answer.get("why", "")), 400), evidence=texts(answer.get("evidence"), 8), note=plain(str(answer.get("note", "")), 500), warning=warning,
        )  # fmt: skip

    def render(self, service, ctx, args):
        from stemsight.render import publish_new

        program, _ = self._ready(ctx)
        project = service.project(args.project_id)
        folder = service.renders(project)
        options = ["--n", str(args.takes), "--seed", str(args.seed), "--json"]
        options += ["--dur", f"{args.seconds:g}"] if args.seconds else []
        options += ["--sound", args.sound] if args.sound else []
        name = "earshot-" + (re.sub(r"[^a-z0-9]+", "-", args.description.lower()).strip("-")[:40].rstrip("-") or "sound")
        with tempfile.TemporaryDirectory(prefix="stemsight-") as made:
            # everything after "--" is words, whatever it looks like
            answer = ask(program, ["make", "-o", str(Path(made) / "take.wav"), *options, "--", args.description])
            takes = sorted((f for f in Path(made).glob("take*.wav") if f.is_file() and not f.is_symlink()), key=lambda f: (len(f.name), f.name))
            if not takes:
                raise PluginError("Earshot made no sound")
            folder.mkdir(exist_ok=True)
            files = []
            for take in takes[: args.takes]:
                handle, part = tempfile.mkstemp(".part", ".earshot-", folder)  # a name of its own: agents call tools in parallel
                os.close(handle)
                part = Path(part)
                try:
                    shutil.copyfile(take, part)
                    part.chmod(0o644)
                    files.append(publish_new(part, folder, name))
                finally:
                    part.unlink(missing_ok=True)
        return Rendered(
            project_id=project.scene.project_id, files=[f.relative_to(folder.parent).as_posix() for f in files], folder=str(folder.parent),
            sound=plain(str(answer.get("sound")), 80), summary=plain(str(answer.get("summary", "")), 400), alternatives=texts(answer.get("also"), 5, 80),
        )  # fmt: skip
