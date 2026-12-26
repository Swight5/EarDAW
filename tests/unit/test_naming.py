import numpy as np
import pytest

from stemsight.engine.naming import Namer
from stemsight.plugins import ClassifierPlugin, PluginContext, TagSpan
from stemsight.plugins.registry import PluginEntry, Registry
from stemsight.schema import Tag


@pytest.fixture
def namer(tmp_path):
    return Namer(Registry({}, []), PluginContext("cpu", tmp_path))


def named(namer, *tags, **kw):
    return [t.label for t in namer.names([Tag(label=label, confidence=c, source="panns") for label, c in tags], **kw)]


def test_only_a_confident_and_telling_label_becomes_a_name(namer):
    assert named(namer, ("Glass", 0.6), ("Music", 0.9), ("Door", 0.1), ("Echo", 0.8)) == ["Glass"]


def test_a_low_note_in_music_is_not_called_a_heartbeat(namer):
    """The tagger calls a lone bass note "Heart murmur" or "Sine wave"."""
    tags = ("Heart murmur", 0.6), ("Sine wave", 0.5), ("Busy signal", 0.4), ("Glass", 0.3)
    assert named(namer, *tags, in_music=True) == ["Glass"]
    assert named(namer, *tags) == ["Heart murmur", "Sine wave", "Busy signal", "Glass"]


def test_hints_leave_out_what_says_nothing(namer):
    tags = [Tag(label=label, confidence=0.2, source="panns") for label in ("Music", "Heart murmur", "Rustle", "Echo")]
    assert [t.label for t in namer.hints(tags, in_music=True)] == ["Rustle"]
    assert [t.label for t in namer.hints(tags)] == ["Heart murmur", "Rustle"]


def test_guesses_about_who_is_speaking_are_not_passed_on(tmp_path):
    """The tagger takes a person reading aloud for a machine. It says who as readily as what, and is often wrong."""

    class Guesser(ClassifierPlugin):
        id, version, license = "guesser", "1", "MIT"
        labels = ("Speech", "Speech synthesizer", "Male speech, man speaking", "Female singing", "Laughter")

        def classify(self, audio, ctx):
            n = audio.samples.shape[1]
            return [TagSpan(label, c, 0, n) for label, c in zip(self.labels, (0.8, 0.9, 0.3, 0.4, 0.2), strict=True)]

    registry = Registry({("classifiers", "guesser"): PluginEntry("classifiers", "guesser", "1", "MIT", "", "test", "here", Guesser)}, [])
    with Namer(registry, PluginContext("cpu", tmp_path)) as namer:
        tags = namer.tags(np.ones((1, 1000), np.float32), 44100)
    assert [(t.label, t.confidence) for t in tags] == [("Speech", 0.9), ("Singing", 0.4), ("Laughter", 0.2)]
