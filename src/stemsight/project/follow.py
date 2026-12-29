"""Tells what changes in a project while somebody records into it.

`revisions.jsonl` gets a line for each step before the step shows in `scene.json`, so new lines are the news, and whoever
writes them does not matter: this program, the command line, or an agent's server.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from stemsight.schema import Scene
from stemsight.schema.validate import check_contract

from .bundle import BundleError, ProjectReader

SHARE = 0.1  # reading frames may take no more than this part of the time, however long the project gets
REST_SEC = 0.5
Message = dict[str, Any]


def frame(scene: Scene) -> dict[str, Any]:
    """Everything about a project but its events."""
    whole = scene.model_dump(mode="json", exclude={"tracks": {"__all__": {"events"}}, "beat_grid": True})
    for t, track in zip(scene.tracks, whole["tracks"], strict=True):
        track["event_count"] = len(t.events)
    return whole | {"beats": [[b.sample, b.bar, b.beat] for b in scene.beat_grid]}


class Follower:
    """Knows a project up to `revision`. Each call of `news` returns what came after that, once."""

    def __init__(self, root: Path, revision: int, rest: float = REST_SEC):
        self.root, self.revision = root, revision
        self._rest = rest
        self._gone = False
        self._log, self._offset = self._file("revisions.jsonl"), 0
        self._scene = self._file("scene.json")
        self._next = 0.0

    def _file(self, name: str) -> tuple[int, int, int] | None:
        """Which file this is, how long, and when it changed."""
        try:
            s = (self.root / name).stat()
            return s.st_ino, s.st_size, s.st_mtime_ns
        except OSError:
            return None

    def news(self) -> list[Message]:
        """New messages: any number of "revision", then maybe one "frame". Or only "replaced" or "gone"."""
        log, scene = self._file("revisions.jsonl"), self._file("scene.json")
        if scene is None or log is None:
            told, self._gone = self._gone, True
            return [] if told else [{"type": "gone"}]
        if self._gone or (self._log and log[0] != self._log[0]) or log[1] < self._offset:
            self._gone, self._log, self._scene, self._offset = False, log, scene, log[1]
            self.revision = self._now()
            return [{"type": "replaced"}]
        out = self._read() if log[1] > self._offset else []
        if scene != self._scene and time.monotonic() >= self._next:
            begun = time.monotonic()
            try:
                out.append({"type": "frame", "frame": frame(ProjectReader(self.root).scene)})
                self._scene = scene
            except (BundleError, OSError):  # it may just be written; the next look will tell
                pass
            self._next = time.monotonic() + max(self._rest, (time.monotonic() - begun) / SHARE)
        self._log = log
        return out

    def _now(self) -> int:
        try:
            return ProjectReader(self.root).scene.meta.revision_id
        except (BundleError, OSError):
            return 0

    def _read(self) -> list[Message]:
        out = []
        with open(self.root / "revisions.jsonl", "rb") as f:
            f.seek(self._offset)
            for line in f:
                if not line.endswith(b"\n"):  # still being written
                    break
                self._offset += len(line)
                try:
                    diff = json.loads(line)
                    check_contract("revision", diff)
                except ValueError:
                    continue
                if diff["to_revision"] > self.revision:
                    self.revision = diff["to_revision"]
                    out.append({
                        "type": "revision", "revision_id": diff["to_revision"], "created_at": diff["created_at"],
                        "refinement_status": diff["refinement_status"], "changes": diff["changes"],
                    })  # fmt: skip
        return out
