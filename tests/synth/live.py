"""Feeds synthetic audio through the real capture path, the way a sound card would."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stemsight.engine.offline import Options
from stemsight.live.session import LiveOptions, LiveSession
from stemsight.live.simulate import Simulated
from stemsight.plugins.registry import discover

REGISTRY = None


def registry():
    global REGISTRY
    REGISTRY = REGISTRY or discover(entry_points=False, user_dir=None)
    return REGISTRY


def record(root: Path, audio: np.ndarray, sr: int = 44100, speed: float = 4.0, kind="microphone", refiner=None, drops=(), stop_at=None, before=None, **options):
    """Run a whole session on (channels, frames) audio. Returns (finished session, messages)."""
    told = []
    live = {k: options.pop(k) for k in list(options) if k in ("max_minutes", "voice_commands", "wake_phrase", "drafts", "ring_sec")}
    source = Simulated(audio, sr, speed=speed, kind=kind, drops=drops)
    s = LiveSession(source, root, Options(**{"quality": "fast", "speech": False, **options}), LiveOptions(**live), registry(), publish=lambda type, **what: told.append({"type": type, **what}), entry_point="test")
    if refiner:
        s.refiner = refiner(s.refiner)
    if before:
        before(s, told)
    s.run()
    return s, told
