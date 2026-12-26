import numpy as np
import pytest

from stemsight.engine.speech import hear_speech
from stemsight.models.weights import default_cache
from stemsight.plugins import (
    AudioBuffer,
    Availability,
    PluginContext,
    TranscriberPlugin,
    TranscriptSegment,
    WordSpan,
)
from tests.synth.audio import SR, chord_progression, drum_loop, song
from tests.synth.speech import speech_at, sung_phrase

TEXT = "good morning everyone please listen carefully"
TIMES = [0.6, 1.3, 2.0, 4.6, 5.3, 6.0]


def fake(words, times, **overrides):
    """A recognizer with Whisper's habit of giving the pause before a word to that word."""

    class Fake(TranscriberPlugin):
        id = overrides.get("id", "fake")
        version = "1"
        license = weights_license = "MIT"
        languages = ("en",)
        regions: list = []

        @classmethod
        def availability(cls, ctx):
            return overrides.get("ready", Availability(True))

        def transcribe(self, audio, regions, ctx, language=None):
            type(self).regions = list(regions)
            if "crash" in overrides:
                raise overrides["crash"]
            spans, last = [], 0.0
            for w, t in zip(words, times, strict=True):
                spans.append(WordSpan(w, int(last * SR), int((t + 0.2) * SR), 0.8, "model"))
                last = t + 0.2
            return [TranscriptSegment(" ".join(words), spans[0].start_sample, spans[-1].end_sample, spans, 0.8, "en")] if spans else []

    return Fake


def hear(x, *plugins, source="vocals_stem", **config):
    audio = AudioBuffer(np.atleast_2d(x).astype(np.float32), SR)
    return hear_speech(audio, plugins, PluginContext("cpu", default_cache(), config), source)


def test_word_starts_are_corrected_to_within_100_ms():
    out = hear(speech_at(TEXT, TIMES, 8.0), fake(TEXT.split(), TIMES))
    words = [w for e in out.events for w in e.words]
    assert [w.text for w in words] == TEXT.split()
    for w, t in zip(words, TIMES, strict=True):
        assert w.start_sec == pytest.approx(t, abs=0.1)
        assert t + 0.15 < w.end_sec < t + 1.0


def test_a_long_pause_starts_a_new_event():
    out = hear(speech_at(TEXT, TIMES, 8.0), fake(TEXT.split(), TIMES))
    assert [e.text for e in out.events] == ["good morning everyone", "please listen carefully"]


def test_events_carry_voice_facts():
    (e, _) = hear(speech_at(TEXT, TIMES, 8.0), fake(TEXT.split(), TIMES)).events
    assert e.voice_mode in ("spoken", "mixed") and e.speaker_id is None and e.language == "en"
    assert e.source == "fake" and e.transcribed_from == "vocals_stem"
    assert e.prosody.pitch_median_hz.value and e.prosody.speaking_rate_wpm.value
    assert all(w.emphasis.value is not None for w in e.words)
    assert abs(e.start_sec * SR - e.start_sample) <= 1 and e.start_sample == e.words[0].start_sample


@pytest.mark.parametrize("name", ["silence", "noise", "drums", "chords"])
def test_no_voice_means_the_recognizer_is_not_even_asked(name):
    """Whisper invents words for noise, so it must never hear any."""
    x = {
        "silence": np.zeros(4 * SR),
        "noise": 0.1 * np.random.default_rng(0).standard_normal(4 * SR),
        "drums": drum_loop(120, 2)[0],
        "chords": chord_progression(["Em", "G"], 120)[0],
    }[name]
    plugin = fake(["Thank", "you."], [1.0, 1.3])
    plugin.regions = None
    assert hear(x, plugin).events == [] and plugin.regions is None


def test_words_heard_in_silence_are_dropped_and_reported():
    x = speech_at("good morning", [0.6, 1.3], 8.0)
    out = hear(x, fake(["good", "morning", "subscribe"], [0.6, 1.3, 6.0]))
    assert [e.text for e in out.events] == ["good morning"]
    assert [d.code for d in out.diagnostics] == ["WORDS_DROPPED"] and "1 word" in out.diagnostics[0].message


def test_singing_is_offered_to_the_recognizer():
    x = sung_phrase()
    plugin = fake(["la"], [0.5])
    hear(x, plugin)
    audible = np.sum(np.convolve(x**2, np.ones(2205) / 2205, "same") > 1e-4)
    assert sum(b - a for a, b in plugin.regions) > 0.7 * audible


def test_falls_back_to_the_next_recognizer():
    x = speech_at("good morning", [0.6, 1.3], 3.0)
    out = hear(
        x,
        fake([], [], id="absent", ready=Availability(False, "not installed")),
        fake([], [], id="broken", crash=RuntimeError("boom")),
        fake(["good", "morning"], [0.6, 1.3], id="works"),
    )
    assert out.events[0].source == "works" and out.plugin.id == "works"
    assert [(d.code, d.severity) for d in out.diagnostics] == [("ASR_UNAVAILABLE", "info"), ("ASR_FAILED", "warning")]


def test_speech_that_nobody_can_transcribe_is_reported_with_its_place():
    out = hear(speech_at("good morning", [0.6, 1.3], 3.0))
    assert out.events == []
    (d,) = out.diagnostics
    assert d.code == "SPEECH_NOT_TRANSCRIBED" and d.start_sample < 0.7 * SR and d.end_sample > 1.4 * SR
    assert out.voice_spans


def test_music_without_vocals_in_the_whole_mix():
    assert hear(song().audio, fake(["hello"], [1.0]), source="mix").events == []
