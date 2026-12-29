"""A track as a WAV file that exists only while it is read, so that a player can ask for any part of it at once."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from stemsight.live.capture import HEADER, LARGEST, wav_header
from stemsight.project import BundleError, ProjectReader

BLOCK = 2**16  # frames


class WavView:
    """32-bit float WAV of one track, or of the original for None. Reads through the project, so live ones work too."""

    def __init__(self, project: ProjectReader, track: str | None):
        meta = project.scene.meta
        self.project, self.track = project, track
        self.frames, self.rate = meta.duration_samples, meta.sample_rate
        self.channels = project.part(track, 0, 1).shape[0]
        self.frame_bytes = 4 * self.channels
        if self.frames * self.frame_bytes > LARGEST:
            raise BundleError("this recording is too long for one WAV file")
        self.header = wav_header(self.frames, self.channels, self.rate)
        self.size = HEADER + self.frames * self.frame_bytes

    def blocks(self, start: int, stop: int) -> Iterator[bytes]:
        """The bytes `start` up to `stop`, in pieces."""
        start, stop = max(0, start), min(stop, self.size)
        if start < min(stop, HEADER):
            yield self.header[start:stop]
        at, end = max(0, start - HEADER), stop - HEADER
        while at < end:
            first = at // self.frame_bytes
            last = min(first + BLOCK, -(-end // self.frame_bytes))
            raw = np.ascontiguousarray(self.project.part(self.track, first, last).T, "<f4").tobytes()
            yield raw[at - first * self.frame_bytes : end - first * self.frame_bytes]
            at = last * self.frame_bytes
