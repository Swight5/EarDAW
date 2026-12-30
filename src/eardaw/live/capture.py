"""From the audio device to the disk. The original is written at once and never changed; whatever the device loses is logged.

    audio callback -> Ring -> drain thread -> Spool (original.wav) -> both passes read from the file

The callback only copies into memory, so slow analysis or a slow disk cannot make it late.
"""

from __future__ import annotations

import math
import os
import struct
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Literal

import numpy as np

LARGEST = 2**32 - 4096  # bytes of samples in a WAV file, whose lengths are 32-bit numbers
HEADER = 58
RING_SEC = 10.0
LONGEST_LOSS_SEC = 60.0  # a device clock that claims more than this is wrong
Cause = Literal["device", "buffer_full", "disk"]


@dataclass(frozen=True, slots=True)
class Gap:
    """Sound that never reached the disk. Silence of the same length stands in for it, so later sounds keep their real time."""

    start_sample: int
    frames: int  # 0 when the device lost sound but could not say how much
    cause: Cause
    exact: bool


class Ring:
    """Audio on its way to the disk, as (frames, channels). One thread writes, one reads, and neither waits for the other."""

    def __init__(self, channels: int, frames: int):
        self._data = np.zeros((frames, channels), np.float32)
        self._written = self._read = 0  # each is changed by one thread only

    @property
    def waiting(self) -> int:
        return self._written - self._read

    def write(self, block: np.ndarray) -> int:
        """Copy in as much as fits and return how many frames that was."""
        size = len(self._data)
        n = min(len(block), size - self.waiting)
        at = self._written % size
        first = min(n, size - at)
        self._data[at : at + first] = block[:first]
        self._data[: n - first] = block[first:n]
        self._written += n  # last, so that the reader never sees frames that are not there yet
        return n

    def read(self, most: int) -> np.ndarray:
        size = len(self._data)
        n = min(most, self.waiting)
        at = self._read % size
        first = min(n, size - at)
        out = np.concatenate([self._data[at : at + first], self._data[: n - first]])
        self._read += n
        return out


def wav_header(frames: int, channels: int, sample_rate: int) -> bytes:
    """The first `HEADER` bytes of a 32-bit float WAV file."""
    frame = 4 * channels
    size = frames * frame
    return (
        struct.pack("<4sI4s", b"RIFF", HEADER - 8 + size, b"WAVE")
        + struct.pack("<4sIHHIIHHH", b"fmt ", 18, 3, channels, sample_rate, sample_rate * frame, frame, 32, 0)
        + struct.pack("<4sII", b"fact", 4, frames)
        + struct.pack("<4sI", b"data", size)
    )


class Spool:
    """A 32-bit float WAV file that grows at its end. Audio is (channels, frames).

    Every flush also brings the header up to date, so after a crash the file is valid up to the last flush.
    """

    def __init__(self, path: Path, sample_rate: int, channels: int):
        self.path, self.sample_rate, self.channels = path, sample_rate, channels
        self.frames = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._out: IO[bytes] = open(path, "wb")
        self._in: IO[bytes] = open(path, "rb")
        self._lock = threading.RLock()  # every step below moves a file position, and several threads write, save and read
        self._out.write(self._header())

    def __enter__(self) -> Spool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _header(self) -> bytes:
        return wav_header(self.frames, self.channels, self.sample_rate)

    def append(self, x: np.ndarray) -> None:
        with self._lock:
            if (self.frames + x.shape[1]) * 4 * self.channels > LARGEST:
                raise OSError(f"{self.path.name} reached the 4 GB limit of WAV files")
            self._out.write(np.ascontiguousarray(x.T, "<f4").tobytes())
            self.frames += x.shape[1]

    def flush(self) -> None:
        with self._lock:  # audio written between these steps would land on the beginning of the recording
            self._out.seek(0)
            self._out.write(self._header())
            self._out.seek(0, os.SEEK_END)
            self._out.flush()

    def read(self, first: int, last: int) -> np.ndarray:
        """Samples `first` up to `last`, or up to the end where there are fewer."""
        first, last = max(0, first), min(last, self.frames)
        if last <= first:
            return np.zeros((self.channels, 0), np.float32)
        with self._lock:
            self._out.flush()
            self._in.seek(HEADER + first * 4 * self.channels)
            raw = self._in.read((last - first) * 4 * self.channels)
        return np.frombuffer(raw, "<f4").reshape(-1, self.channels).T.copy()

    def close(self) -> None:
        with self._lock:
            if not self._out.closed:
                self.flush()
                os.fsync(self._out.fileno())
                self._out.close()
                self._in.close()


class Recorder:
    """Takes blocks from an audio callback and brings them to the disk, gaps included."""

    def __init__(
        self,
        spool: Spool,
        ring_sec: float = RING_SEC,
        limit_sec: float | None = None,
        on_audio: Callable[[int], None] = lambda frames: None,
        on_gap: Callable[[Gap], None] = lambda gap: None,
    ):
        self.spool, self.on_audio, self.on_gap = spool, on_audio, on_gap
        self.ring = Ring(spool.channels, max(1, round(ring_sec * spool.sample_rate)))
        self.limit = None if limit_sec is None else round(limit_sec * spool.sample_rate)
        self.limit_reached = threading.Event()
        self.failed: OSError | None = None
        self.gaps: list[Gap] = []
        self._losses: deque[tuple[int, int, Cause, bool]] = deque()  # (frames that came before, frames lost, cause, exact)
        self._accepted = self._drained = 0
        self._next_adc: float | None = None  # when the device should record the first frame of the next block
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- the audio thread ----------------------------------------------------------------------------

    def callback(self, block: np.ndarray, frames: int, time: Any, status: Any) -> None:
        """What PortAudio calls. Must return quickly, so it only copies and counts."""
        rate, adc = self.spool.sample_rate, float(time.inputBufferAdcTime)
        if status.input_overflow:
            lost = 0
            if self._next_adc is not None and math.isfinite(adc) and 0 < adc - self._next_adc < LONGEST_LOSS_SEC:
                lost = round((adc - self._next_adc) * rate)
            self._losses.append((self._accepted, lost, "device", lost > 0))  # before the block, so the reader cannot miss it
        self._next_adc = adc + frames / rate
        fit = self.ring.write(block)
        self._accepted += fit
        if fit < frames:
            self._losses.append((self._accepted, frames - fit, "buffer_full", True))

    # -- the disk thread -----------------------------------------------------------------------------

    def _lose(self, frames: int, cause: Cause, exact: bool) -> None:
        last = self.gaps[-1] if self.gaps else None
        if last and last.cause == cause and exact and last.exact and last.start_sample + (0 if cause == "disk" else last.frames) == self.spool.frames:
            self.gaps[-1] = replace(last, frames=last.frames + frames)
            return
        self.gaps.append(Gap(self.spool.frames, frames, cause, exact))
        self.on_gap(self.gaps[-1])

    def _put(self, x: np.ndarray) -> int:
        """Append (channels, frames) audio, cut at the time limit. Returns how much was written."""
        n = x.shape[1]
        if self.limit is not None and self.spool.frames + n >= self.limit:
            n = self.limit - self.spool.frames
            self.limit_reached.set()
        if n and self.failed is None:
            try:
                self.spool.append(x[:, :n])
            except OSError as e:
                self.failed = e
        return n

    def drain(self) -> int:
        """Bring everything that is waiting to the disk and return how many frames the file has now."""
        waiting = self.ring.waiting  # counted before looking at the losses: any loss among these frames is known by now
        while waiting or (self._losses and self._losses[0][0] <= self._drained):
            if self._losses and self._losses[0][0] <= self._drained:
                _, lost, cause, exact = self._losses.popleft()
                if not self.limit_reached.is_set():
                    self._lose(lost, cause, exact)
                    self._put(np.zeros((self.spool.channels, lost), np.float32))
                continue
            most = min(waiting, self._losses[0][0] - self._drained) if self._losses else waiting
            block = self.ring.read(most)
            self._drained += len(block)
            waiting -= len(block)
            if self.limit_reached.is_set():
                continue
            wanted = self._put(block.T)
            if self.failed is not None:
                self._lose(wanted, "disk", True)
        if self.failed is None:
            self.spool.flush()
        self.on_audio(self.spool.frames)
        return self.spool.frames

    def start(self, every_sec: float = 0.05) -> None:
        def run() -> None:
            while not self._stop.wait(every_sec):
                self.drain()

        self._thread = threading.Thread(target=run, name="eardaw-disk", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Finish after the device has stopped calling. Everything it delivered is on the disk afterwards."""
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.drain()
