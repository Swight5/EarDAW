"""Live words: a voice detector decides when to listen, and only words that two looks agree on are shown."""

import numpy as np
import pytest

from stemsight.live.dictation import Dictation, Ear, agreed
from stemsight.plugins import AudioBuffer, TranscriptSegment, WordSpan
from stemsight.schema import SpeechEvent
from tests.synth.audio import SR
from tests.synth.speech import speech_at

TEXT, TIMES = "good morning everyone please listen", [1.0, 1.6, 2.2, 2.8, 3.3]


class Fake:
    """A recognizer that hears one word per half second."""

    opened: list = []

    def __init__(self):
        self.heard, self.closed = 0, False
        Fake.opened.append(self)

    def _segment(self, final):
        n = max(1, self.heard // 8000)
        words = [WordSpan(f"w{i}", i * 8000, i * 8000 + 6000, 0.8, "estimated") for i in range(n)]
        return [TranscriptSegment(" ".join(w.text for w in words), 0, words[-1].end_sample, words, 0.8, "en", is_final=final)]

    def accept(self, audio):
        assert audio.sample_rate == 16000 and audio.samples.shape[0] == 1
        self.heard += audio.samples.shape[1]
        return self._segment(False)

    def finish(self):
        return self._segment(True)

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fresh():
    Fake.opened = []


def listen(x, sr=SR, block=0.1, open_stream=Fake):
    d, out = Dictation(sr, open_stream), {}
    for a in range(0, len(x), round(block * sr)):
        for e in d.accept(x[a : a + round(block * sr)]):
            out[e.id] = e
    for e in d.finish():
        out[e.id] = e
    return d, list(out.values())


@pytest.mark.parametrize("sr", [44100, 48000, 16000])
def test_the_ear_opens_and_closes_around_a_voice(sr):
    import soxr

    x = soxr.resample(speech_at(TEXT, TIMES, 6), SR, sr).astype(np.float32)
    ear, spans, y = Ear(sr), [], []
    for a in range(0, len(x), 1000):
        for phrase in ear.accept(x[a : a + 1000]):
            y.append(phrase.audio)
            if phrase.ended:
                spans.append((phrase.start / 16000, (phrase.start + sum(map(len, y))) / 16000))
                y = []
    ((start, end),) = spans
    assert 0.5 < start < 1.0 and 3.6 < end < 5.2


@pytest.mark.parametrize("sound", ["silence", "noise", "hum", "loud noise"])
def test_without_a_voice_no_recognizer_ever_runs(sound):
    t, g = np.arange(8 * SR) / SR, np.random.default_rng(0)
    x = {"silence": 0 * t, "noise": 0.02 * g.standard_normal(len(t)), "loud noise": 0.3 * g.standard_normal(len(t)), "hum": 0.3 * np.sin(2 * np.pi * 120 * t)}[sound]
    _, events = listen(x.astype(np.float32))
    assert events == [] and Fake.opened == []


def test_one_phrase_is_one_event_that_grows_and_then_ends():
    x = speech_at(TEXT, TIMES, 6).astype(np.float32)
    d, seen = Dictation(SR, Fake), []
    for a in range(0, len(x), 4410):
        seen += d.accept(x[a : a + 4410])
    assert len({e.id for e in seen}) == 1 and isinstance(seen[0], SpeechEvent)
    texts = [e.text for e in seen]
    assert all(b.startswith(a) or not e.is_final for a, b, e in zip(texts, texts[1:], seen[1:], strict=False))
    assert [e.is_final for e in seen] == [False] * (len(seen) - 1) + [True] and len(seen) >= 3
    e = seen[-1]
    assert (e.status, e.source_pass, e.transcribed_from, e.content_trust) == ("draft", "A", "mix", "untrusted")
    assert 0.4 < e.start_sec < 1.2 and e.words[0].timing == "estimated" and all(s.closed for s in Fake.opened)


def test_an_endless_voice_is_cut_into_phrases():
    word = speech_at("listen", [0.0], 0.55)
    x = np.tile(word, 100).astype(np.float32)
    _, events = listen(x)
    assert len(events) >= 2 and all(e.end_sec - e.start_sec <= 21 for e in events)


def test_a_recognizer_that_crashes_is_told_once_and_does_not_stop_the_recording():
    class Broken(Fake):
        def accept(self, audio):
            raise RuntimeError("boom")

    d, events = listen(speech_at(TEXT, TIMES, 6).astype(np.float32), open_stream=Broken)
    assert events == [] and d.failed == "RuntimeError: boom"


@pytest.mark.parametrize(
    ("before", "now", "shown"),
    [("", "I", ""), ("I think", "I think that", "I think"), ("the sick", "the sixth of", "the"), ("Hello there", "hello, there you", "hello, there"), ("a b", "", "")],
)
def test_only_words_heard_twice_are_shown(before, now, shown):
    assert " ".join(agreed(before.split(), now.split())) == shown


def test_audio_buffer_is_mono_16k():
    assert AudioBuffer(np.zeros((1, 4), np.float32), 16000).samples.dtype == np.float32
