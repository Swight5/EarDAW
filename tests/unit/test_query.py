import pytest

from stemsight.plugins.testing import sample_analysis
from stemsight.views.query import Query, chord_name, find


@pytest.fixture(scope="module")
def scene():
    return sample_analysis().scene


def types(found):
    return {m.event.type for m in found}


def test_everything_in_order_of_time(scene):
    found = find(scene, Query())
    assert len(found) == sum(len(t.events) for t in scene.tracks)
    starts = [m.event.start_sample for m in found]
    assert starts == sorted(starts)


@pytest.mark.parametrize("kind", ["note", "chord", "drum_hit", "sfx", "speech", "unclassified"])
def test_by_type(scene, kind):
    found = find(scene, Query(type=kind))
    assert found and types(found) == {kind}
    assert len(found) == sum(e.type == kind for t in scene.tracks for e in t.events)


@pytest.mark.parametrize(("asked", "hits"), [("Em", 1), ("G", 1), ("Gm", 0), ("E", 0), ("Emin", 1), ("em", 1)])
def test_by_chord(scene, asked, hits):
    found = find(scene, Query(chord=asked))
    assert len(found) == hits and types(found) <= {"chord"}


@pytest.mark.parametrize(("asked", "name"), [("Bb", "A#"), ("Dbm7", "C#m7"), ("e minor", "Em"), ("G major", "G"), ("F#°", "F#dim"), ("CM7", "Cmaj7"), ("C-", "Cm"), ("A♭/C", "G#/C"), ("dsus4", "Dsus4"), ("BbMaj7", "A#maj7"), ("N", "N")])
def test_the_ways_to_write_a_chord(asked, name):
    assert chord_name(asked) == name


@pytest.mark.parametrize("asked", ["H", "hello", "", "E9#11", "Em then G"])
def test_what_is_no_chord(scene, asked):
    with pytest.raises(ValueError, match="chord"):
        find(scene, Query(chord=asked))


def test_by_tag_in_any_case_and_as_part_of_a_word(scene):
    assert [m.event.tags[0].label for m in find(scene, Query(tag="door"))] == ["Door"]
    assert find(scene, Query(tag="DOO")) and not find(scene, Query(tag="window"))


def test_by_what_was_said_across_words_case_and_commas(scene):
    (m,) = find(scene, Query(text="Now, WE are"))
    assert m.event.type == "speech" and [w.text for w in m.event.words[m.words[0] : m.words[1]]] == ["now", "we", "are"]
    assert not find(scene, Query(text="ow we")), "half a word is not a word"
    assert not find(scene, Query(text="home hey"))


def test_a_phrase_that_is_said_twice_is_found_twice(scene):
    copy = scene.model_copy(deep=True)
    speech = next(e for e in copy.track("vocals").events if e.type == "speech")
    speech.words[3].text = "hey"
    assert [m.words for m in find(copy, Query(text="hey"))] == [(0, 1), (3, 4)]


def test_speech_without_word_times_is_searched_as_a_whole(scene):
    copy = scene.model_copy(deep=True)
    speech = next(e for e in copy.track("vocals").events if e.type == "speech")
    speech.words = []
    assert [m.words for m in find(copy, Query(text="we are"))] == [None]


def test_by_pitch(scene):
    low = find(scene, Query(pitch_min=40, pitch_max=43, track="bass"))
    assert {m.event.midi_pitch for m in low} == {40, 43} and types(low) == {"note"}
    assert types(find(scene, Query(pitch_min=60))) == {"note"}


def test_by_drum_and_bar(scene):
    assert len(find(scene, Query(drum="snare", bars=(3, 3)))) == 2


def test_by_confidence(scene):
    assert all(m.event.confidence >= 0.9 for m in find(scene, Query(min_confidence=0.9)))


def test_filters_that_no_event_can_meet_together_are_a_mistake(scene):
    with pytest.raises(ValueError, match="chord and text"):
        find(scene, Query(chord="Em", text="hey"))
    with pytest.raises(ValueError, match="type and drum"):
        find(scene, Query(type="note", drum="kick"))
    with pytest.raises(ValueError, match="pitch_min"):
        find(scene, Query(pitch_min=60, pitch_max=50))


def test_a_track_that_does_not_exist(scene):
    with pytest.raises(KeyError, match="tracks are drums"):
        find(scene, Query(track="guitar"))


def test_a_text_without_a_word(scene):
    with pytest.raises(ValueError, match="text"):
        find(scene, Query(text="?!"))


def test_words_only_from_the_bars_that_were_asked_for(scene):
    """One phrase can run through several bars. "home" is said in only one of them."""
    copy = scene.model_copy(deep=True)
    speech = next(e for e in copy.track("vocals").events if e.type == "speech")
    sr, last = copy.meta.sample_rate, speech.words[-1]
    speech.start_sample, speech.start_sec, speech.end_sample, speech.end_sec = 0, 0.0, 8 * sr, 8.0
    last.start_sample, last.start_sec, last.end_sample, last.end_sec = round(2.1 * sr), 2.1, round(2.5 * sr), 2.5
    assert [len(find(copy, Query(text="home", bars=(b, b)))) for b in (1, 2, 3, 4)] == [0, 1, 0, 0]
    speech.words = []
    assert len(find(copy, Query(text="home", bars=(4, 4)))) == 0 or find(copy, Query(text="home", bars=(4, 4)))[0].words is None
