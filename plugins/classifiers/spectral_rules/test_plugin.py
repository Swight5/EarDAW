from stemsight.plugins.testing import ClassifierContract, load_plugin


class TestPlugin(ClassifierContract):
    plugin_cls = load_plugin(__file__)


import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tests.synth import audio as synth  # noqa: E402


@pytest.mark.parametrize(
    "sound, label",
    [
        (synth.tone(69, 1.0), "Tone"),
        (synth.kick(), "Impact"),
        (synth.hihat(), "Impact"),
        (np.random.default_rng(0).standard_normal(44100) * 0.1, "Noise"),
        (synth.noise_burst(1.0), "Noise"),
    ],
)
def test_names_basic_sound_shapes(tmp_path, sound, label):
    from stemsight.plugins import AudioBuffer, PluginContext

    x = AudioBuffer(sound[None].astype(np.float32), 44100)
    spans = TestPlugin.plugin_cls().classify(x, PluginContext("cpu", tmp_path))
    assert max(spans, key=lambda s: s.confidence).label == label
