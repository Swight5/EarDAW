"""Finds speech with Silero VAD (MIT)."""

from __future__ import annotations

import numpy as np

from stemsight.audit.coverage import runs
from stemsight.dsp.onsets import resample

from .runtime import session

RATE, CHUNK, CONTEXT = 16000, 512, 64
CHUNK_SEC = CHUNK / RATE
START, KEEP = 0.5, 0.35
MIN_SPEECH_SEC, MIN_PAUSE_SEC, PAD_SEC = 0.2, 0.6, 0.12


class Vad:
    """The detector with its memory, for audio that arrives bit by bit."""

    def __init__(self) -> None:
        self._net = session("silero_vad.onnx")
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros(CONTEXT, np.float32)

    def accept(self, y: np.ndarray) -> np.ndarray:
        """One probability per 32 ms of mono 16 kHz audio, whose length must be a multiple of 512 samples."""
        n, rate = len(y) // CHUNK, np.array(RATE, np.int64)
        padded = np.concatenate([self._context, y.astype(np.float32)])
        out = np.zeros(n, np.float32)
        for i in range(n):
            frame = padded[None, i * CHUNK : i * CHUNK + CONTEXT + CHUNK]
            p, self._state = self._net.run(["output", "stateN"], {"input": frame, "state": self._state, "sr": rate})
            out[i] = np.asarray(p).item()
        self._context = padded[-CONTEXT:]
        return out


def speech_probability(y: np.ndarray) -> np.ndarray:
    """One probability per 32 ms of a whole recording in mono 16 kHz audio."""
    return Vad().accept(np.pad(y, (0, -len(y) % CHUNK)))


def speech_regions(x: np.ndarray, sr: int, probability: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Sample ranges of mono audio that contain speech. Pauses under 0.6 s stay inside a region."""
    p = speech_probability(resample(x, sr, RATE)) if probability is None else probability
    out = []
    for a, b in runs(p >= KEEP, max_gap=int(MIN_PAUSE_SEC / CHUNK_SEC)):
        if p[a:b].max() >= START and np.sum(p[a:b] >= KEEP) * CHUNK_SEC >= MIN_SPEECH_SEC:
            start = max(0, int((a * CHUNK_SEC - PAD_SEC) * sr))
            out.append((start, min(len(x), int((b * CHUNK_SEC + PAD_SEC) * sr))))
    return out
