import numpy as np

from stemsight.plugins import AudioBuffer
from stemsight.plugins.testing import ClassifierContract, load_plugin


class TestPlugin(ClassifierContract):
    plugin_cls = load_plugin(__file__)

    def test_white_noise(self, plugin, ctx):
        x = 0.1 * np.random.default_rng(0).standard_normal((1, 2 * 44100)).astype(np.float32)
        spans = plugin.classify(AudioBuffer(x, 44100), ctx)
        assert max(spans, key=lambda s: s.confidence).label in {"White noise", "Static", "Noise"}

    def test_long_audio_is_tagged_in_pieces(self, plugin, ctx):
        r = np.random.default_rng(0)
        x = np.concatenate([0.1 * r.standard_normal(10 * 44100), 0.2 * np.sin(np.arange(10 * 44100) * 0.03)])
        spans = plugin.classify(AudioBuffer(x[None].astype(np.float32), 44100), ctx)
        assert len({s.start_sample for s in spans}) == 2
