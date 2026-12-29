"""The live connection of the studio: what happens in this program, and what changes in the project that is being looked at.

Everything goes to the page as JSON objects with a "type". Apart from the service's own messages these are:

hello      projects, recording    first of all
projects   projects               one came or went
watching   project_id, revision   the answer to {"type": "watch", "project_id", "revision"}
revision   revision_id, refinement_status, changes    one line of revisions.jsonl
frame      frame                  everything but the events, after it was saved
critique   report                 when a recording is finished
replaced   gone                   load the project again, or it is not there any more
error      error                  something in the last message made no sense
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable
from functools import partial
from typing import Any

from anyio import to_thread
from starlette.websockets import WebSocket, WebSocketDisconnect

from stemsight.plugins import PluginError
from stemsight.project import BundleError, ProjectReader
from stemsight.project.follow import Follower
from stemsight.service import Message, SceneService

log = logging.getLogger("stemsight.studio")
LOOK_SEC = 0.1  # how often the project is looked at
FIRST_SEC = 30.0  # how long a recording may take to begin
LIST_SEC = 2.0  # how often the list of projects is made
WAITING = 2000  # messages for a page that does not read them
LATER = {"revision"}  # the page gets these from the project itself, whoever records


class Feed:
    def __init__(self, service: SceneService, projects: Callable[[], list[dict[str, Any]]], find: Callable[[str], ProjectReader], recording: Callable[[], Any]):
        self.service, self.projects, self.find, self.recording = service, projects, find, recording
        self._pages: set[asyncio.Queue[Message | None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lister: asyncio.Task[None] | None = None
        self._unsubscribe = service.subscribe(self._hear)

    @property
    def connections(self) -> int:
        return len(self._pages)

    def _hear(self, m: Message) -> None:
        """Called by whatever thread has news."""
        if m["type"] not in LATER and self._loop and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):  # the server is just ending
                self._loop.call_soon_threadsafe(self.tell, m)

    def tell(self, m: Message) -> None:
        for page in list(self._pages):
            self._put(page, m)

    def _put(self, page: asyncio.Queue[Message | None], m: Message | None) -> None:
        try:
            page.put_nowait(m)
        except asyncio.QueueFull:  # a page that is that far behind starts over
            while not page.empty():
                page.get_nowait()
            page.put_nowait(None)

    def close(self) -> None:
        self._unsubscribe()
        if self._lister:
            self._lister.cancel()

    async def _list(self) -> None:
        """Tells about new projects for as long as somebody is there."""
        known: Any = None
        while self._pages:
            begun = time.monotonic()
            there = await to_thread.run_sync(self.projects)
            now = sorted((p["project_id"], p["path"]) for p in there)
            if known is not None and now != known:
                self.tell({"type": "projects", "projects": there})
            known = now
            await asyncio.sleep(max(LIST_SEC, 20 * (time.monotonic() - begun)))
        self._lister = None

    async def connect(self, socket: WebSocket) -> None:
        await socket.accept()
        self._loop = asyncio.get_running_loop()
        page: asyncio.Queue[Message | None] = asyncio.Queue(WAITING)
        self._pages.add(page)
        if self._lister is None or self._lister.done():
            self._lister = asyncio.create_task(self._list())
        self._put(page, {"type": "hello", "projects": await to_thread.run_sync(self.projects), "recording": self.recording()})
        follower: asyncio.Task[None] | None = None
        sender = asyncio.create_task(self._send(socket, page))
        try:
            while True:
                try:
                    project_id, revision = self._wanted(await socket.receive_text())
                except ValueError as e:
                    self._put(page, {"type": "error", "error": str(e)})
                    continue
                if follower:
                    follower.cancel()
                follower = asyncio.create_task(self._follow(page, project_id, revision))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self._pages.discard(page)
            for task in (sender, follower):
                if task:
                    task.cancel()

    @staticmethod
    def _wanted(text: str) -> tuple[str, int]:
        try:
            m = json.loads(text)
            if m["type"] != "watch" or not isinstance(m["project_id"], str) or type(m["revision"]) is not int or m["revision"] < 0:
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError) as e:
            raise ValueError('send {"type": "watch", "project_id": "...", "revision": 0}') from e
        return m["project_id"], m["revision"]

    async def _send(self, socket: WebSocket, page: asyncio.Queue[Message | None]) -> None:
        while (m := await page.get()) is not None:
            try:
                await socket.send_text(json.dumps(m, ensure_ascii=False, allow_nan=False, default=str))
            except (WebSocketDisconnect, RuntimeError):
                return
            except ValueError as e:
                log.warning("a message could not be sent: %s", e)
        with contextlib.suppress(RuntimeError):
            await socket.close(1013, "too slow")

    async def _begin(self, project_id: str, revision: int) -> Follower:
        """A recording has a name a moment before it has its first sound, and only then there is a project."""
        for _ in range(int(FIRST_SEC / LOOK_SEC)):
            try:
                return await to_thread.run_sync(lambda: self.service.follow(self.find(project_id), revision))
            except (ValueError, PluginError, BundleError, OSError):
                if (self.recording() or {}).get("project_id") != project_id:
                    raise
                await asyncio.sleep(LOOK_SEC)
        raise ValueError("this recording has not begun")

    async def _follow(self, page: asyncio.Queue[Message | None], project_id: str, revision: int) -> None:
        try:
            follower = await self._begin(project_id, revision)
        except (ValueError, PluginError, BundleError, OSError) as e:
            return self._put(page, {"type": "error", "error": str(e), "project_id": project_id})
        self._put(page, {"type": "watching", "project_id": project_id, "revision": revision})
        while True:
            for m in await to_thread.run_sync(follower.news):
                self._put(page, {**m, "project_id": project_id})
                if m["type"] == "frame" and m["frame"]["meta"]["refinement_status"] == "locked":
                    try:
                        report = await to_thread.run_sync(partial(self._judge, project_id))
                        self._put(page, {"type": "critique", "project_id": project_id, "report": report})
                    except (ValueError, PluginError, BundleError, OSError) as e:
                        log.warning("the mix could not be checked: %s", e)
            await asyncio.sleep(LOOK_SEC)

    def _judge(self, project_id: str) -> Any:
        return self.service.critique(self.find(project_id)).model_dump(mode="json")
