"""Feeds synthetic audio through the real capture path, the way a sound card would."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stemsight.engine.offline import Options
from stemsight.live.session import LiveOptions, LiveSession
from stemsight.live.simulate import Simulated
from stemsight.models.weights import default_cache
from stemsight.plugins import PluginContext
from stemsight.plugins.base import can_run
from stemsight.plugins.registry import discover

REGISTRY = None


def registry():
    global REGISTRY
    REGISTRY = REGISTRY or discover(entry_points=False, user_dir=None)
    return REGISTRY


def needs_speech_models():
    """Without them a session still records, but it has no words, so a test about words has nothing to look at."""
    pytest.importorskip("sentencepiece", reason="needs `uv sync --extra live`")
    ctx = PluginContext("cpu", default_cache())
    ready = [can_run(registry().get("asr_dictation", name), ctx) for name in ("moonshine", "mlx_whisper", "faster_whisper")]
    if not ready[0].ok or not (ready[1].ok or ready[2].ok):
        pytest.skip(next((r.reason for r in ready if not r.ok), None) or "needs speech models")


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
