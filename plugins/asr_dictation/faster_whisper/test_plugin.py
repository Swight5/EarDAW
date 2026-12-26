from difflib import SequenceMatcher

import numpy as np
import pytest

from stemsight.plugins import AudioBuffer, PluginContext, PluginUnavailable
from stemsight.plugins.testing import TranscriberContract, load_plugin
from tests.synth.audio import SR
from tests.synth.speech import speech_at

WORDS = "the quick brown fox jumps over the lazy dog"
TIMES = [0.5 + 0.7 * i for i in range(9)]


class TestPlugin(TranscriberContract):
    plugin_cls = load_plugin(__file__)
    config = {"quality": "fast"}

    @pytest.mark.parametrize(
        "config, model",
        [
            ({"quality": "fast"}, "whisper-base-ct2"),
            ({"quality": "deep"}, "whisper-large-v3-turbo-ct2"),
            ({"quality": "fast", "asr_model": "whisper-large-v3-turbo-ct2"}, "whisper-large-v3-turbo-ct2"),
        ],
    )
    def test_which_model_it_uses(self, config, model, tmp_path):
        ctx = PluginContext("cpu", tmp_path, config)
        assert {w.name.split("/")[0] for w in self.plugin_cls.downloads(ctx)} == {model}

    def test_an_unknown_model_is_refused_with_the_choices(self, tmp_path):
        ctx = PluginContext("cpu", tmp_path, {"asr_model": "whisper-huge"})
        with pytest.raises(PluginUnavailable, match="whisper-huge.*whisper-base-ct2, whisper-large-v3-turbo-ct2"):
            self.plugin_cls.downloads(ctx)

    @pytest.mark.models
    def test_hears_a_sentence_and_when_each_word_is_said(self, plugin, ctx):
        x = speech_at(WORDS, TIMES, 8.0)
        out = plugin.transcribe(AudioBuffer(x[None].astype(np.float32), SR), [(int(0.3 * SR), int(6.9 * SR))], ctx)
        words = [w for s in out for w in s.words]
        heard = [w.text.lower().strip(".,!?") for w in words]
        assert SequenceMatcher(None, heard, WORDS.split()).ratio() >= 0.85, heard
        assert out[0].language == "en" and 0 < out[0].confidence <= 1
        for t, name in zip(TIMES, WORDS.split(), strict=True):  # Whisper counts the pause before a word as part of it
            middle = (t + 0.15) * SR
            assert any(h == name and w.start_sample < middle < w.end_sample + 0.1 * SR for h, w in zip(heard, words, strict=True)), (name, t)
