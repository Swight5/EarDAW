import pytest

from stemsight.engine.naming import Namer
from stemsight.plugins import PluginContext
from stemsight.plugins.registry import Registry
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
