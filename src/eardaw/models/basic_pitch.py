"""Note activity from Spotify's basic-pitch network (Apache-2.0)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .runtime import session

RATE = 22050
HOP = 256
FRAME_SEC = HOP / RATE
LOWEST = 21  # MIDI pitch of the first of 88 bins; `contour` has three bins per semitone
WINDOW, FRAMES = 43844, 172
STEP = 141  # frames between windows; a whole number, so every window shares one frame grid
EDGE = 8  # frames at each end of a window that lack context and are ignored
PAD = 24
_ramp = (np.arange(FRAMES - STEP - 2 * EDGE) + 1) / (FRAMES - STEP - 2 * EDGE + 1)
_WEIGHT = np.ones(FRAMES)
_WEIGHT[: EDGE + len(_ramp)] = np.concatenate([np.zeros(EDGE), _ramp])
_WEIGHT[STEP + EDGE :] = np.concatenate([1 - _ramp, np.zeros(EDGE)])
_OUTPUTS = {"onset": "StatefulPartitionedCall:2", "note": "StatefulPartitionedCall:1", "contour": "StatefulPartitionedCall:0"}


@dataclass
class NoteActivity:
    """Probabilities per frame; frame i is centred on second `i * FRAME_SEC`."""

    onset: np.ndarray  # (frames, 88)
    note: np.ndarray  # (frames, 88)
    contour: np.ndarray  # (frames, 264)


def note_activity(y: np.ndarray, batch: int = 16) -> NoteActivity:
    """Run on mono 22.05 kHz audio of any length."""
    total = 1 + len(y) // HOP
    windows = max(1, int(np.ceil((total + PAD - EDGE) / STEP)))
    padded = np.zeros((windows - 1) * STEP * HOP + WINDOW + PAD * HOP, np.float32)
    padded[PAD * HOP : PAD * HOP + len(y)] = y
    length = windows * STEP + FRAMES
    out = {"onset": np.zeros((length, 88), np.float32), "note": np.zeros((length, 88), np.float32), "contour": np.zeros((length, 264), np.float32)}
    net = session("nmp.onnx")
    for first in range(0, windows, batch):
        ks = range(first, min(first + batch, windows))
        x = np.stack([padded[k * STEP * HOP : k * STEP * HOP + WINDOW] for k in ks])[:, :, None]
        for name, y_out in zip(out, map(np.asarray, net.run(list(_OUTPUTS.values()), {net.get_inputs()[0].name: x})), strict=True):
            for k, frames in zip(ks, y_out, strict=True):
                out[name][k * STEP : k * STEP + FRAMES] += frames * _WEIGHT[:, None].astype(np.float32)
    return NoteActivity(**{k: v[PAD : PAD + total] for k, v in out.items()})
