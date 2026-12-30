"""One recording at a time, running behind a front end that has other things to do: the MCP server and the studio."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from eardaw.plugins import PluginError

if TYPE_CHECKING:
    from eardaw.engine.offline import Options
    from eardaw.live.session import LiveOptions, Source
    from eardaw.project import ProjectReader
    from eardaw.service import Message, SceneService

MOST_COMMANDS = 50


class Background:
    def __init__(self, service: SceneService):
        self.service = service
        self._news = threading.Condition()
        self._thread: threading.Thread | None = None
        self._over = True
        self._started: Message | None = None
        self._finished: Message = {}
        self._project: ProjectReader | None = None
        self._error: BaseException | None = None
        self._commands: deque[Message] = deque(maxlen=MOST_COMMANDS)
        self._takes_commands = False
        service.subscribe(self._hear)

    def _hear(self, m: Message) -> None:
        with self._news:
            if m["type"] == "listen_started":
                self._started = m
            elif m["type"] == "listen_finished":
                self._finished = m
            elif m["type"] == "voice_command" and (m["accepted"] or m["reason"] == "unknown_command"):
                self._commands.append(m)
            self._news.notify_all()

    @property
    def running(self) -> bool:
        return not self._over  # not whether the thread is alive: it still is for a moment after its last word

    def allowed(self, live: LiveOptions) -> LiveOptions:
        """The same options with the longest time that the owner of the microphone allows, if none was given. Raises if it is off."""
        limit = self.service.check_microphone(replace(live, max_minutes=live.max_minutes or 1e-9)).max_minutes
        return live if live.max_minutes else replace(live, max_minutes=limit)

    def start(self, options: Options | None = None, live: LiveOptions | None = None, device: str | None = None, target: str | None = None, entry_point: str = "library", source: Source | None = None) -> Message:
        """Open the microphone and return what was opened. Raises if its owner has not allowed that, or if it fails.

        A `source` plays its part, and then no microphone is used and nobody has to allow one.
        """
        from eardaw.live.session import LiveOptions

        with self._news:
            if self.running:
                raise PluginError("a recording is running already; stop it first")
            live = live or LiveOptions()
            live = live if source else self.allowed(live)
            self._started, self._finished, self._project, self._error = None, {}, None, None
            self._commands.clear()
            self._takes_commands, self._over = live.voice_commands, False
            self._thread = threading.Thread(target=self._run, args=(target, options, live, device, entry_point, source), name="eardaw-recording", daemon=True)
            self._thread.start()
            self._news.wait_for(lambda: self._started or self._error or not self.running)
            if self._started:
                return self._started
            raise self._error or PluginError("the recording ended before it began")

    def _run(self, target: str | None, options: Options | None, live: LiveOptions, device: str | None, entry_point: str, source: Source | None) -> None:
        project, error = None, None
        try:
            project = self.service.listen(target, options, live, source=source, device=device, entry_point=entry_point)
        except BaseException as e:
            error = e
        with self._news:
            self._project, self._error, self._over = project, error, True
            self._news.notify_all()

    def ask_to_stop(self) -> None:
        if session := self.service.session:
            session.stop()

    def stop(self) -> tuple[ProjectReader, Message]:
        """End the recording, wait until it is fully analysed, and return it. One that ended by itself is returned as well."""
        thread = self._thread
        if thread is None:
            raise PluginError("nothing is being recorded")
        self.ask_to_stop()
        thread.join()
        if self._error:
            raise self._error
        assert self._project
        return self._project, self._finished

    def close(self, patience: float = 120) -> None:
        """For the end of the program. What was recorded is on the disk already, and this lets the analysis finish."""
        if self._thread:
            self.ask_to_stop()
            self._thread.join(patience)

    def no_commands(self) -> str | None:
        """Why nobody can give a command by voice alone now, or None if somebody can."""
        if not self.running:
            return "nothing is being recorded"
        if not self._takes_commands:
            return "this recording was started without voice commands"
        return self._started.get("no_commands") if self._started else None

    def wait_command(self, seconds: float, gone: Callable[[], bool] = lambda: False) -> Message | None:
        """The next spoken command or request that nobody has been given yet. None after `seconds`, or when the recording ends.

        `gone` tells whether whoever asked has given up. Nothing is taken for them then, so the next one gets it.
        """
        end = time.monotonic() + seconds
        with self._news:
            while not self._commands or gone():
                left = end - time.monotonic()
                if left <= 0 or not self.running or self._finished or gone():
                    return None
                self._news.wait(min(left, 0.5))
            return self._commands.popleft()
