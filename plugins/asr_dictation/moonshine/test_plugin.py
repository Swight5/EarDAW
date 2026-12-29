import numpy as np
import pytest
import soxr

from stemsight.plugins import AudioBuffer, PluginUnavailable
from stemsight.plugins.testing import TranscriberContract, load_plugin
from tests.synth.audio import SR
from tests.synth.speech import speech_at

WORDS, TIMES = "please listen carefully everyone", [0.4, 0.9, 1.4, 2.1]


def plain(text):
    return "".join(c for c in text.lower() if c.isalpha() or c == " ").split()


class TestPlugin(TranscriberContract):
    plugin_cls = load_plugin(__file__)

    @pytest.mark.models
    def test_hears_a_phrase_and_marks_its_word_times_as_estimates(self, plugin, ctx):
        x = speech_at(WORDS, TIMES, 4.0).astype(np.float32)
        (s,) = plugin.transcribe(AudioBuffer(x[None], SR), [(int(0.2 * SR), int(3.2 * SR))], ctx)
        assert plain(s.text) == WORDS.split() and {w.timing for w in s.words} == {"estimated"}
        assert max(abs(w.start_sample / SR - t) for w, t in zip(s.words, TIMES, strict=True)) < 0.5

    @pytest.mark.models
    def test_a_stream_hears_more_and_more_of_a_phrase(self, plugin, ctx):
        y = soxr.resample(speech_at(WORDS, TIMES, 3.0), SR, 16000).astype(np.float32)
        stream, seen = plugin.open_stream(ctx), []
        for a in range(0, len(y), 8000):
            seen += [(s.text, s.is_final) for s in stream.accept(AudioBuffer(y[None, a : a + 8000], 16000, a))]
        (last,) = stream.finish()
        stream.close()
        assert last.is_final and plain(last.text) == WORDS.split() and len(seen) >= 3 and not any(final for _, final in seen)

    @pytest.mark.models
    def test_other_languages_are_refused_rather_than_misheard(self, plugin, ctx):
        with pytest.raises(PluginUnavailable, match="only understands English"):
            plugin.open_stream(ctx, "de")
