"""Streams what StemSight is doing as JSON lines, so any program can follow along."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from stemsight.plugins import ConnectorPlugin


class JsonlStream(ConnectorPlugin):
    id = "jsonl_stream"
    version = "1.0.0"
    license = "MIT"

    def __init__(self):
        self._leave = None
        self._file = None

    def start(self, service, ctx):
        path = ctx.config.get("jsonl_path")
        if path:
            path = Path(str(path))
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(path, "a", encoding="utf-8")
        self._leave = service.subscribe(self._write)

    def _write(self, message):
        time = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        out = self._file or sys.stdout
        out.write(json.dumps({"time": time, **message}, ensure_ascii=False) + "\n")
        out.flush()

    def stop(self):
        leave, self._leave = self._leave, None
        if leave:
            leave()
        file, self._file = self._file, None
        if file:
            file.close()
