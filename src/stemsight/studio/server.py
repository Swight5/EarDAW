"""The studio's server. It only translates between the browser and `SceneService`, and listens on this computer only."""

from __future__ import annotations

import logging
import os
import re
import socket
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket

import stemsight
from stemsight.engine.offline import Options
from stemsight.folders import NotAllowed
from stemsight.live.background import Background
from stemsight.live.microphone import MicrophoneError
from stemsight.live.session import LiveOptions, Source
from stemsight.plugins import PluginError, PluginUnavailable, can_run
from stemsight.plugins.registry import PluginNotFound
from stemsight.project import BundleError, ProjectReader
from stemsight.project.follow import frame
from stemsight.service import MicrophoneOff, SceneService
from stemsight.settings import SettingsError, settings_path
from stemsight.views.packet import LEAST

from .feed import Feed
from .guard import Guard

log = logging.getLogger("stemsight.studio")
PORT = 8420
PAGE = Path(__file__).parent / "static"
HOST = "127.0.0.1"
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


class Missing(ValueError):
    """Asked for something that is not there."""


class Asked(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Export(Asked):
    exporter: str = Field(min_length=1, max_length=64)
    config: dict[str, str | int | bool] = Field(default_factory=dict, max_length=20)


class RenderPart(Asked):
    solo: list[str] | None = Field(None, min_length=1, max_length=50)
    mute: list[str] | None = Field(None, min_length=1, max_length=50)
    start_sec: float | None = Field(None, ge=0)
    end_sec: float | None = Field(None, gt=0)


class Listen(Asked):
    quality: Literal["fast", "deep"] = "fast"
    speech: bool | None = None  # None: if the models for it are here
    voice_commands: bool | None = None
    language: str | None = Field(None, pattern=r"^[a-z]{2,3}$")


class Hold(Asked):
    down: bool


def part_of(asked: str | None, size: int) -> tuple[int, int] | None:
    """The bytes a Range header asks for, as (first, end). None for the whole file. Raises ValueError when there are none."""
    m = _RANGE.fullmatch(asked.strip()) if asked else None
    if not m or not (m[1] or m[2]):
        return None  # several ranges or another unit: allowed to be ignored
    if not m[1]:
        first, end = max(0, size - int(m[2])), size
    else:
        first, end = int(m[1]), min(size, int(m[2]) + 1 if m[2] else size)
    if first >= end:
        raise ValueError(asked)
    return first, end


class Studio:
    """One server with one page, and the one recording that it may have running."""

    host = HOST

    def __init__(self, service: SceneService, port: int = PORT, simulate: Callable[[], Source] | None = None, theme: str = "midnight"):
        self.service, self.simulate = service, simulate
        self.recording = Background(service)
        self.theme = service.theme(theme)
        self._open: dict[str, tuple[ProjectReader, tuple[int, int, int]]] = {}
        self._lock = threading.Lock()
        self._socket = socket.create_server((HOST, port), reuse_port=False)
        self.port: int = self._socket.getsockname()[1]
        self.url = f"http://{HOST}:{self.port}"
        self.feed = Feed(service, self.projects, self.project, self.now_recording)
        config = uvicorn.Config(
            Guard(self._app(), self.port), log_level="warning", server_header=False, access_log=False, ws="websockets-sansio", ws_max_size=65536,
            timeout_graceful_shutdown=2, lifespan="off",
        )  # fmt: skip
        self._server = uvicorn.Server(config)
        self._thread: threading.Thread | None = None

    # -- running -----------------------------------------------------------------------------------------

    def serve(self) -> None:
        """Until Ctrl-C."""
        try:
            self._server.run([self._socket])
        finally:
            self.feed.close()
            self.recording.close()
            self._socket.close()

    def start(self) -> None:
        """In the background. Returns when the page can be opened."""
        self._thread = threading.Thread(target=self.serve, name="stemsight-studio", daemon=True)
        self._thread.start()
        while not self._server.started and self._thread.is_alive():
            time.sleep(0.01)

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread:
            self._thread.join(30)

    # -- what the page asks for ----------------------------------------------------------------------------

    def projects(self) -> list[dict[str, Any]]:
        return [{"project_id": p.project_id, "path": str(p.path), "name": p.path.stem, "changed": p.changed} for p in self.service.projects()]

    @staticmethod
    def _stamp(root: Path) -> tuple[int, int, int]:
        s = (root / "scene.json").stat()
        return s.st_ino, s.st_size, s.st_mtime_ns

    def project(self, project_id: str) -> ProjectReader:
        """The project, read again only when it has changed: a player asks many times a second."""
        with self._lock:
            known = self._open.get(project_id)
            try:
                if known and self._stamp(known[0].root) == known[1]:
                    self.service.existing(known[0].root)
                    return known[0]
            except OSError:
                pass
            root = next((p.path for p in self.service.projects() if p.project_id == project_id), None)
            if root is None:
                raise Missing("there is no such project")
            stamp, reader = self._stamp(root), self.service.open(root)
            _ = reader.scene
            self._open.pop(project_id, None)
            self._open[project_id] = (reader, stamp)
            while len(self._open) > 4:
                del self._open[next(iter(self._open))]
            return reader

    def now_recording(self) -> dict[str, Any] | None:
        s = self.service.session
        return {"project_id": s.project_id, "device": s.source.name, "max_minutes": s.live.max_minutes} if s and self.recording.running else None

    def session(self) -> dict[str, Any]:
        try:
            mine, problem = self.service.settings(), None
        except SettingsError as e:
            mine, problem = None, str(e)
        ctx = self.service.context()
        return {
            "version": stemsight.__version__,
            "theme": {"name": self.theme.name, "colors": dict(self.theme.colors)},
            "microphone": {"allowed": bool(mine and mine.microphone_allowed), "settings": str(settings_path()), "problem": problem},
            "wake_phrase": mine.wake_phrase if mine else None,
            "simulated": self.simulate().name if self.simulate else None,
            "recording": self.now_recording(),
            "exporters": [{"id": e.id, "name": e.cls.format_name, "summary": e.summary} for e in self.service.registry.list("exporters") if can_run(e.cls, ctx).ok],  # type: ignore[attr-defined]
        }

    def _track(self, project: ProjectReader, name: str) -> str | None:
        if name == "original":
            return None
        if name not in {t.name for t in project.scene.tracks}:
            raise Missing("there is no such track")
        return name

    def sound(self, request: Request, project_id: str, name: str) -> Response:
        project = self.project(project_id)
        view = self.service.sound(project, self._track(project, name))
        tag = f'"{project.scene.project_id}-{project.scene.meta.revision_id}-{view.size}"'
        head = {"accept-ranges": "bytes", "etag": tag, "cache-control": "no-cache", "content-type": "audio/wav"}
        if request.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers={"etag": tag})
        try:
            part = part_of(request.headers.get("range"), view.size) if request.headers.get("if-range", tag) == tag else None
        except ValueError:
            return Response(status_code=416, headers={**head, "content-range": f"bytes */{view.size}"})
        first, end = part or (0, view.size)
        head["content-length"] = str(end - first)
        if part:
            head["content-range"] = f"bytes {first}-{end - 1}/{view.size}"
        blocks: Iterator[bytes] = view.blocks(first, end) if request.method == "GET" else iter(())
        return StreamingResponse(blocks, 206 if part else 200, head)

    def render_file(self, project_id: str, path: str) -> Response:
        """A file from the project's renders, or a whole folder of them as FOLDER.zip."""
        project = self.project(project_id)
        renders, parts = self.service.renders(project), Path(path).parts
        if not parts or Path(path).is_absolute() or any(p.startswith(".") or "\\" in p for p in parts):
            raise Missing("there is no such file")
        there = renders / path
        folder = there.with_suffix("") if there.suffix == ".zip" and not there.exists() else None
        target = folder or there
        if not target.exists():
            raise Missing("there is no such file")
        found = self.service.existing(target)
        if not found.is_relative_to(renders.resolve()):
            raise NotAllowed("this is not a file of the project")
        if folder and found.is_dir():
            return self._zip(found, f"{project_id}-{folder.name}.zip")
        if not found.is_file():
            raise Missing("there is no such file")
        return FileResponse(found, filename=found.name, headers={"cache-control": "no-store"})

    @staticmethod
    def _zip(folder: Path, name: str) -> Response:
        handle, made = tempfile.mkstemp(".zip", "stemsight-")
        os.close(handle)
        with zipfile.ZipFile(made, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in sorted(folder.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    z.write(f, f.relative_to(folder).as_posix())
        return FileResponse(made, filename=name, headers={"cache-control": "no-store"}, background=BackgroundTask(os.unlink, made))

    def export(self, project_id: str, a: Export) -> dict[str, Any]:
        project = self.project(project_id)
        files = self.service.export(project, a.exporter, None, a.config)
        renders = self.service.renders(project)
        folder = files[0].relative_to(renders).parts[0] if files else a.exporter
        return {"folder": folder, "path": str(renders / folder), "files": [{"name": f.relative_to(renders / folder).as_posix(), "bytes": f.stat().st_size} for f in files]}

    def render(self, project_id: str, a: RenderPart) -> dict[str, Any]:
        project = self.project(project_id)
        seconds = None
        if a.start_sec is not None or a.end_sec is not None:
            seconds = (a.start_sec or 0.0, project.scene.meta.duration_sec if a.end_sec is None else a.end_sec)
        r = self.service.reassemble(project, a.solo, a.mute, None, seconds)
        return {"file": r.path.name, "path": str(r.path), "tracks": r.tracks, "adds_up": r.check.passed, "start_sec": r.start_sec, "end_sec": r.end_sec}

    def listen(self, a: Listen) -> dict[str, Any]:
        source = self.simulate() if self.simulate else None
        live = LiveOptions(voice_commands=a.voice_commands is not False, wake_phrase=self.service.settings().wake_phrase)
        if source is None:
            live = self.recording.allowed(live)
        options, note = Options(quality=a.quality, speech=a.speech is not False, language=a.language), None
        try:
            self.service.needs_nothing(options, live)
        except PluginUnavailable as e:
            if a.speech or a.voice_commands or a.quality == "deep":
                raise
            note = str(e)
            options = Options(quality=a.quality, speech=False)
            live = LiveOptions(max_minutes=live.max_minutes)
            self.service.needs_nothing(options, live)
        m = self.recording.start(options, live, entry_point="studio", source=source)
        return {"project_id": m["project_id"], "device": m["device"], "max_minutes": m["max_minutes"], "no_commands": m["no_commands"], "speech": options.speech, "note": note}

    def hold(self, a: Hold) -> dict[str, Any]:
        if not (session := self.service.session):
            raise PluginError("nothing is being recorded")
        session.hold(a.down)
        return {"ok": True}

    def end(self) -> dict[str, Any]:
        """Ask the recording to end. The page hears `listen_finished` when its analysis is complete."""
        if not self.recording.running:
            raise PluginError("nothing is being recorded")
        self.recording.ask_to_stop()
        return {"ok": True}

    # -- the routes ------------------------------------------------------------------------------------------

    def _app(self) -> FastAPI:
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        self._explain_errors(app)
        of = "/api/projects/{project_id}"

        @app.get("/api/session")
        def session() -> Any:
            return JSONResponse(self.session(), headers={"cache-control": "no-store"})

        @app.get("/api/projects")
        def projects() -> Any:
            return self.projects()

        @app.get(of + "/scene")
        def scene(project_id: str) -> Any:
            project = self.project(project_id)
            s, report = project.scene, project.critique
            return JSONResponse({
                "frame": frame(s), "events": {t.name: [e.model_dump(mode="json", exclude={"position"}) for e in t.events] for t in s.tracks},
                "critique": report.model_dump(mode="json") if report else None,
            }, headers={"cache-control": "no-store"})  # fmt: skip

        @app.get(of + "/packet")
        def packet(project_id: str, max_tokens: int = 4000) -> Any:
            if not LEAST <= max_tokens <= 200_000:
                raise HTTPException(422, f"max_tokens must be between {LEAST} and 200000")
            return self.service.packet(self.project(project_id), max_tokens)

        @app.get(of + "/overview")
        def overview(project_id: str) -> Any:
            text, tokens = self.service.overview(self.project(project_id))
            return {"text": text, "estimated_tokens": tokens}

        @app.get(of + "/search")
        def search(project_id: str, q: str = "") -> Any:
            return self.service.search(self.project(project_id), q[:1000])

        @app.get(of + "/critique")
        def critique(project_id: str) -> Any:
            return self.service.critique(self.project(project_id))

        @app.get(of + "/peaks/{name}")
        def peaks(project_id: str, name: str, first: int = 0) -> Any:
            project = self.project(project_id)
            data = self.service.peaks(project, self._track(project, name), max(0, first)).tobytes()
            return Response(data, media_type="application/octet-stream", headers={"cache-control": "no-store"})

        @app.api_route(of + "/audio/{name}.wav", methods=["GET", "HEAD"])
        def sound(request: Request, project_id: str, name: str) -> Any:
            return self.sound(request, project_id, name)

        @app.get(of + "/renders/{path:path}")
        def render_file(project_id: str, path: str) -> Any:
            return self.render_file(project_id, path)

        @app.post(of + "/export")
        def export(project_id: str, a: Export) -> Any:
            return self.export(project_id, a)

        @app.post(of + "/render")
        def render(project_id: str, a: RenderPart) -> Any:
            return self.render(project_id, a)

        @app.post("/api/listen/start")
        def start(a: Listen) -> Any:
            return self.listen(a)

        @app.post("/api/listen/stop")
        def stop() -> Any:
            return self.end()

        @app.post("/api/listen/hold")
        def hold(a: Hold) -> Any:
            return self.hold(a)

        @app.websocket("/api/live")
        async def live(ws: WebSocket) -> None:
            await self.feed.connect(ws)

        @app.get("/api/{rest:path}")
        def nothing(rest: str) -> Any:
            raise HTTPException(404, "there is nothing here")

        app.mount("/", StaticFiles(directory=PAGE, html=True, check_dir=False))
        return app

    @staticmethod
    def _explain_errors(app: FastAPI) -> None:
        def says(status: int, code: str) -> Callable[[Request, Any], Any]:
            def answer(_: Request, e: Any) -> Response:
                return JSONResponse({"error": str(e.args[0]) if e.args else type(e).__name__, "code": code}, status)

            return answer

        for kind, status, code in (
            (Missing, 404, "missing"), (MicrophoneOff, 403, "microphone_off"), (NotAllowed, 403, "not_allowed"), (PluginUnavailable, 409, "unavailable"), (PluginNotFound, 409, "no_plugin"),
            (PluginError, 409, "conflict"), (BundleError, 409, "project"), (SettingsError, 409, "settings"), (MicrophoneError, 409, "microphone"), (ValueError, 422, "invalid"),
        ):  # fmt: skip
            app.add_exception_handler(kind, says(status, code))

        @app.exception_handler(HTTPException)
        def known(_: Request, e: HTTPException) -> Response:
            return JSONResponse({"error": str(e.detail), "code": "http"}, e.status_code)

        @app.exception_handler(RequestValidationError)
        def invalid(_: Request, e: RequestValidationError) -> Response:
            wrong = "; ".join(f"{'.'.join(map(str, x['loc'][1:]))}: {x['msg']}" for x in e.errors()[:5])
            return JSONResponse({"error": wrong, "code": "invalid"}, 422)

        @app.exception_handler(OSError)
        def disk(_: Request, e: OSError) -> Response:
            log.warning("%s", e)
            return JSONResponse({"error": f"the computer refused to read or write a file: {e.strerror or type(e).__name__}", "code": "disk"}, 500)

        @app.exception_handler(Exception)
        def bug(_: Request, e: Exception) -> Response:  # the server logs it
            return JSONResponse({"error": "a mistake in StemSight; the terminal has the details", "code": "bug"}, 500)
