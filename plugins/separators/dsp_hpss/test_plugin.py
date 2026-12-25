from stemsight.plugins.testing import SeparatorContract, load_plugin


class TestPlugin(SeparatorContract):
    plugin_cls = load_plugin(__file__)


def test_drums_bass_and_chords_land_in_the_right_stems(tmp_path):
    import numpy as np

    from stemsight.plugins import AudioBuffer, PluginContext
    from tests.synth.audio import song

    s = song(sfx_at=None)
    p = TestPlugin.plugin_cls()
    out = p.separate(AudioBuffer(s.audio, 44100), PluginContext("cpu", tmp_path, {"segment_scale": 1.0}))
    for stem in ("drums", "bass", "other"):
        x = out[stem].samples.ravel()
        share = {k: abs(np.dot(x, v.ravel())) / np.linalg.norm(v) for k, v in s.stems.items()}
        assert max(share, key=share.get) == stem, share
