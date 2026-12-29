"""Plays audio into the capture path as a sound card would: block by block, on a clock, with the losses a real device can have."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

BLOCK = 1024


class Simulated:
    def __init__(
        self, audio: np.ndarray, sample_rate: int, speed: float = 1.0, kind: Literal["microphone", "file"] = "file", name: str = "simulated", drops: Sequence[tuple[int, int]] = ()
    ):
        """`speed` 1 is real time. `drops` are (first frame, frames) that the pretended device loses."""
        self.audio, self.sample_rate, self.speed, self.kind, self.name = audio, sample_rate, speed, kind, name
        self.channels = audio.shape[0]
        self._drops = sorted(drops)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, callback: Callable[[Any, int, Any, Any], None], ended: Callable[[], None]) -> None:
        def run() -> None:
            begun, at, lost, drops = time.monotonic(), 0, False, list(self._drops)
            x, n = np.ascontiguousarray(self.audio.T, np.float32), self.audio.shape[1]
            while at < n and not self._stop.is_set():
                if drops and at >= drops[0][0]:
                    at, lost = at + drops.pop(0)[1], True
                    continue
                last = min(n, at + BLOCK, drops[0][0] if drops else n)
                wait = begun + last / self.sample_rate / self.speed - time.monotonic()
                if wait > 0 and self._stop.wait(wait):
                    return
                callback(x[at:last], last - at, SimpleNamespace(inputBufferAdcTime=1.0 + at / self.sample_rate), SimpleNamespace(input_overflow=lost))
                at, lost = last, False
            if not self._stop.is_set():
                ended()

        self._thread = threading.Thread(target=run, name="stemsight-simulated-device", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join()
