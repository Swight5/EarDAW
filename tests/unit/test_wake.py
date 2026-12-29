"""The wake phrase detector, on real synthetic voices."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from stemsight.live.commands import WakeWord
from stemsight.models.weights import WeightError
from stemsight.plugins import PluginUnavailable
from tests.synth.speech import CACHE

pytestmark = pytest.mark.models


def detector(phrase):
    pytest.importorskip("sherpa_onnx", reason="needs `uv sync --extra live`")
    pytest.importorskip("sentencepiece", reason="needs `uv sync --extra live`")
    try:
        return WakeWord(phrase)
    except PluginUnavailable as e:
        if isinstance(e.__cause__, WeightError):
            pytest.skip("needs the downloaded wake phrase model")
        raise


def said(text, voice):
    path = CACHE / f"say-{voice}-{''.join(c for c in text.lower() if c.isalnum())[:60]}.wav"
    if not path.exists():
        if not shutil.which("say"):
            pytest.skip("needs macOS voices")
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["say", "-v", voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path), text], check=True, timeout=60)
    x = sf.read(path, dtype="float32")[0]
    return np.concatenate([x, np.zeros(10000, np.float32)])


def times(wake, x):
    wake.begin()
    return [round(a / 16000, 1) for a in range(0, len(x), 1600) if wake.accept(x[a : a + 1600])]


@pytest.fixture(scope="module")
def wake():
    return detector("hey stemsight")


@pytest.mark.parametrize("voice", ["Samantha", "Daniel", "Karen"])
def test_it_hears_the_phrase_and_nothing_else(wake, voice):
    assert len(times(wake, said("Hey StemSight, stop listening.", voice))) == 1
    for other in ("Please stop listening to that song.", "Hey, step aside, the site is closed.", "They said the system might be ready."):
        assert times(wake, said(other, voice)) == []


def test_it_stays_quiet_in_noise(wake):
    assert times(wake, (0.1 * np.random.default_rng(0).standard_normal(20 * 16000)).astype(np.float32)) == []


def test_another_phrase_can_be_chosen_but_only_in_english():
    assert len(times(detector("okay studio"), said("Okay studio, mark this.", "Samantha"))) == 1
    with pytest.raises(PluginUnavailable, match="English letters"):
        WakeWord("你好")
