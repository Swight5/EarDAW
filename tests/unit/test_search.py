"""Typing what you are looking for. All of it works without a network, and says how it understood the question."""

import pytest

from stemsight.audit.critique import critique
from stemsight.plugins.testing import sample_analysis
from stemsight.schema import Finding
from stemsight.views.search import search


@pytest.fixture(scope="module")
def scene():
    return sample_analysis().scene


@pytest.fixture(scope="module")
def report(scene):
    a = sample_analysis()
    found = [
        Finding(id="f1", check="masking", severity="warning", confidence=0.9, tracks=["drums", "bass"], start_sec=2.0, end_sec=4.0, bar_start=2, bar_end=2, measured=0.8, threshold=0.5, unit="overlap", summary="Kick and bass share their energy"),
        Finding(id="f2", check="clipping", severity="error", confidence=0.9, tracks=[], start_sec=6.0, end_sec=6.1, bar_start=4, bar_end=4, measured=8, threshold=3, unit="samples", summary="The mix is clipped"),
    ]
    return critique(a.scene, a.mix, a.audio).model_copy(update={"findings": found})


def hits(scene, report, text):
    return search(scene, report, text).hits


@pytest.mark.parametrize(("text", "kind", "count"), [
    ("snare hits in bar 2", "drum_hit", 2),
    ("snare in bars 1-2", "drum_hit", 4),
    ("snare bar 1 to 3", "drum_hit", 6),
    ("kick", "drum_hit", 8),
    ("hi-hat bar 1", "drum_hit", 8),
    ("all the hats in bar 1", "drum_hit", 8),
    ("chords Em", "chord", 1),
    ("where is the G major chord", "chord", 1),
    ("Em", "chord", 1),
    ("chords", "chord", 4),
    ("e minor", "chord", 1),
    ("bass notes in bar 1", "note", 4),
    ("notes above E4", "note", 3),
    ("notes below E2 on the bass", "note", 4),
    ("where they say hey now", "speech", 1),
    ("where they say \"home\"", "speech", 1),
    ("when does somebody sing we are", "speech", 1),
    ("home", "speech", 1),
    ("door", "sfx", 1),
    ("door slam", "sfx", 1),
    ("sound effects", "sfx", 1),
    ("sfx", "sfx", 1),
    ("unclassified", "unclassified", 1),
    ("unknown sounds", "unclassified", 1),
    ("what is unexplained", "unclassified", 1),
    ("kick bass masking", "finding", 1),
    ("clipping", "finding", 1),
    ("problems in bar 4", "finding", 1),
    ("mix problems", "finding", 2),
    ("errors", "finding", 1),
])  # fmt: skip
def test_what_people_type(scene, report, text, kind, count):
    found = search(scene, report, text)
    assert [h.kind for h in found.hits] == [kind] * count, found.understood
    assert found.total == count and found.understood
    assert all(h.end_sec > h.start_sec >= 0 and h.title for h in found.hits)


def test_every_hit_says_where_to_jump(scene, report):
    hit = hits(scene, report, "snare in bar 2")[0]
    assert hit.track == "drums" and hit.bar == 2 and hit.start_sec == pytest.approx(2.5) and hit.event_id.startswith("ev_")
    word = hits(scene, report, "they say now")[0]
    assert word.start_sec == pytest.approx(1.0) and word.track == "vocals" and word.content_trust == "untrusted"
    fault = hits(scene, report, "masking")[0]
    assert fault.tracks == ["drums", "bass"] and fault.finding_id == "f1" and fault.track == "drums"


@pytest.mark.parametrize(("text", "start"), [("bar 3", 4.0), ("go to bar 3", 4.0), ("0:05", 5.0), ("0:05.5", 5.5), ("at 5.5 s", 5.5), ("5.5 seconds", 5.5)])
def test_places(scene, report, text, start):
    (hit,) = hits(scene, report, text)
    assert hit.kind == "place" and hit.start_sec == pytest.approx(start) and hit.end_sec > start


def test_a_time_limits_what_is_found(scene, report):
    assert [h.start_sec for h in hits(scene, report, "snare after 0:06")] == [6.5, 7.5]
    assert [h.start_sec for h in hits(scene, report, "snare before 1.0 s")] == [0.5]


def test_certainty(scene, report):
    assert all(h.confidence < 0.5 for h in hits(scene, report, "uncertain notes"))
    assert not hits(scene, report, "notes over 95% sure")


def test_nothing_found_says_how_it_was_understood(scene, report):
    found = search(scene, report, "tom hits in bar 2")
    assert not found.hits and "tom" in found.understood and "bar 2" in found.understood
    found = search(scene, report, "bagpipes")
    assert not found.hits and "bagpipes" in found.understood
    found = search(scene, report, "snare in bar 99")
    assert not found.hits and "there are no bars 99-99" in found.understood


@pytest.mark.parametrize("text", ["", "   ", "?", "((((", "\\", "bar", "bars 9-2", "a" * 5000, "0" * 400, "bar " + "9" * 400, "notes above Q9", "*", "\0", "🥁", "[a-z]+$" * 50, "in in in", "not"])
def test_no_text_is_a_crash(scene, report, text):
    found = search(scene, report, text)
    assert isinstance(found.understood, str) and len(found.understood) < 400


def test_long_lists_end(scene, report):
    found = search(scene, report, "hihat", limit=5)
    assert len(found.hits) == 5 and found.total == 32


def test_works_without_a_report_or_a_beat(scene, report):
    assert not hits(scene, None, "masking")
    free = scene.model_copy(update={"beat_grid": []})
    assert "no bars" in search(free, report, "snare in bar 2").understood
    assert len(hits(free, report, "snare")) == 8
