"""Names sounds with the PANNs MobileNetV2 network (Kong et al., CC BY 4.0) and AudioSet's 527 labels."""

from __future__ import annotations

from functools import lru_cache

import librosa
import numpy as np

from stemsight.dsp.onsets import resample

from .runtime import DATA, session

RATE, HOP = 32000, 320
SHORTEST = 1.0  # seconds; shorter clips are padded, because the network misreads fragments
LEVEL = 0.1  # every window is brought to -20 dBFS, so quiet sounds are named as readily as loud ones
SILENT = 1e-4
LABELS = tuple((DATA / "audioset_labels.txt").read_text("utf-8").splitlines())
GROUPS = {
    "voice": [*range(0, 38), 254, 255],
    "music": [i for i in range(137, 283) if not 200 <= i <= 207],  # bells and chimes can be plain sounds
}
VAGUE = frozenset([*range(504, 513), 500, 518, 519, 524, 525, 526])  # "Sound effect", "Silence", "Echo"...


@lru_cache(maxsize=1)
def _mel() -> np.ndarray:
    return librosa.filters.mel(sr=RATE, n_fft=1024, n_mels=64, fmin=50, fmax=14000)


def _log_mel(y: np.ndarray) -> np.ndarray:
    power = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)) ** 2
    return (10 * np.log10(np.maximum(_mel() @ power, 1e-10))).T.astype(np.float32)


def scores(x: np.ndarray, sr: int, window: float = 10.0, hop: float = 10.0, batch: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """(start of each window in seconds, scores as (windows, 527)) for mono audio of any length."""
    y = resample(x, sr, RATE)
    size = int(window * RATE)
    last = max(0, len(y) - size)
    starts = np.unique(np.append(np.arange(0, last, int(hop * RATE)), last)).astype(int)
    out = np.zeros((len(starts), len(LABELS)), np.float32)
    clips = {}
    for i, s in enumerate(starts):
        clip = y[s : s + size]
        rms = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2))) if len(clip) else 0.0
        if rms > SILENT:
            clip = clip * (LEVEL / rms)
            clips[i] = np.pad(clip, (0, max(0, int(SHORTEST * RATE) - len(clip))))
    net = session("panns_mobilenetv2.onnx")
    order = list(clips)
    for k in range(0, len(order), batch):
        rows = order[k : k + batch]  # all windows have one length, because only a lone short clip is padded
        out[rows] = np.asarray(net.run(None, {"logmel": np.stack([_log_mel(clips[i]) for i in rows])[:, None]})[0])
    return starts / RATE, out


def group(p: np.ndarray, name: str) -> np.ndarray:
    """Strongest score within "voice" or "music" for each row."""
    return p[:, GROUPS[name]].max(1)
