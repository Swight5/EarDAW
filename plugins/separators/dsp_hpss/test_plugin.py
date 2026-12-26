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


def test_a_kick_leaves_the_bass_and_nothing_is_left_over(tmp_path):
    """A kick is too long to look sudden and too narrow to look broadband, so the low end has its own rule."""
    import numpy as np

    from stemsight.dsp.drums import classify_drums
    from stemsight.plugins import AudioBuffer, PluginContext
    from tests.synth.audio import SR, place, random_kit, song
    from tests.synth.score import macro_f1

    scores = []
    for seed, bpm in ((3, 120), (11, 92), (5, 105)):
        s, kit = song(bpm, sfx_at=None), random_kit(seed)
        drums = np.zeros(s.audio.shape[1])
        for t, name in s.drums:
            place(drums, 0.36 * kit[name], t)
        drums = np.stack([drums, drums]).astype(np.float32)
        mix = s.stems["bass"] + s.stems["other"] + drums
        out = {k: v.samples for k, v in TestPlugin.plugin_cls().separate(AudioBuffer(mix, SR), PluginContext("cpu", tmp_path)).items()}

        def holds(stem, truth, out=out):
            return float(np.sum(out[stem] * truth) / np.sum(truth**2))

        assert holds("drums", drums) > 0.6 and holds("bass", drums) < 0.4  # the last of a long kick looks steady
        assert holds("bass", s.stems["bass"]) > 0.8 and holds("other", s.stems["other"]) > 0.9
        assert abs(np.sum((mix - sum(out.values())) * mix) / np.sum(mix**2)) < 1e-3
        scores.append(macro_f1([(h.time, h.drum) for h in classify_drums(out["drums"].mean(0), SR, mix.mean(0))], s.drums, 0.03))
    assert np.mean(scores) >= 0.90, scores


def test_a_recording_cut_off_in_the_middle_of_a_note_does_not_click(tmp_path):
    import numpy as np

    from stemsight.audit.coverage import significant_regions
    from stemsight.plugins import AudioBuffer, PluginContext

    t = np.arange(3 * 44100) / 44100
    for hz in (82.4, 440.3, 1318.5):
        x = 0.3 * np.stack([np.sin(2 * np.pi * hz * t)] * 2).astype(np.float32)
        out = TestPlugin.plugin_cls().separate(AudioBuffer(x, 44100), PluginContext("cpu", tmp_path))
        assert [r for r in significant_regions(out["drums"].samples, x, 44100) if r[0] > 44100] == []
