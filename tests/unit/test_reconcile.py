"""The rules by which a later, better look at the same sound replaces an earlier one."""

import numpy as np
import pytest

from stemsight.live.reconcile import continue_events, judge_drafts, quiet_cut
from stemsight.schema import ChordEvent, DrumEvent, NoteEvent, SfxEvent, SpeechEvent, Tag, Word, event_id
from tests.synth.audio import SR, tone


def times(start, end):
    a, b = round(start * SR), round(end * SR)
    return {"start_sample": a, "end_sample": b, "start_sec": a / SR, "end_sec": b / SR, "confidence": 0.8, "source": "test"}


def note(start, end, pitch=60, **k):
    return NoteEvent(id=event_id("n", start, pitch, k), **times(start, end), midi_pitch=pitch, velocity=80, **k)


def hit(start, drum="kick", **k):
    return DrumEvent(id=event_id("d", start, drum, k), **times(start, start + 0.1), drum=drum, velocity=90, **k)


def chord(start, end, symbol="Em", **k):
    return ChordEvent(id=event_id("c", start, symbol, k), **times(start, end), symbol=symbol, root="E", quality="min", bass="E", **k)


def sound(start, end, label="Rain", **k):
    return SfxEvent(id=event_id("s", start, label, k), **times(start, end), tags=[Tag(label=label, confidence=0.8, source="t")], level_dbfs=-20, **k)


def say(text, starts, length=0.3, **k):
    words = [Word(text=w, start_sample=round(t * SR), end_sample=round((t + length) * SR), start_sec=t, end_sec=t + length, timing="model", confidence=0.9) for w, t in zip(text.split(), starts, strict=True)]
    return SpeechEvent(id=event_id("w", text, starts, k), **times(starts[0], starts[-1] + length), text=text, transcribed_from="mix", words=words, **k)


DRAFT = {"status": "draft", "source_pass": "A"}


class TestDrafts:
    def judge(self, drafts, refined, onsets=(), transcribed=True):
        return {v.event.id: v for v in judge_drafts([(t, e) for t, e in drafts], refined, onsets, transcribed)}

    def test_a_match_within_50_ms_replaces_the_draft(self):
        d, far, r = hit(1.0, **DRAFT), hit(2.0, **DRAFT), hit(1.049, "snare")
        got = self.judge([("drums", d), ("drums", far)], [r])
        assert got[d.id].by == [r.id] and got[d.id].reason == "replaced_by_pass_b" and not got[d.id].survives
        assert got[far.id].by == [] and not got[far.id].survives

    def test_notes_must_also_agree_in_pitch(self):
        d = note(1.0, 1.5, 60, **DRAFT)
        assert self.judge([("bass", d)], [note(1.01, 1.4, 60)])[d.id].by
        assert not self.judge([("bass", d)], [note(1.2, 1.4, 61)])[d.id].by

    def test_what_lasts_a_while_matches_by_overlap(self):
        d = chord(2.3, 4.0, "G", **DRAFT)  # half a second late is normal for a quick guess at a chord
        assert self.judge([("chords_harmony", d)], [chord(2.0, 4.0, "G")])[d.id].by
        assert not self.judge([("chords_harmony", d)], [chord(0.0, 2.5, "G")])[d.id].by

    def test_an_unmatched_draft_with_an_onset_survives_at_half_confidence(self):
        d = hit(1.0, **DRAFT)
        v = self.judge([("drums", d)], [], onsets=[1.03])[d.id]
        assert v.survives and v.event.confidence == pytest.approx(0.4) and v.event.status == "refined" and v.event.source_pass == "A"

    def test_without_an_onset_it_goes_and_says_why(self):
        d = hit(1.0, **DRAFT)
        v = self.judge([("drums", d)], [], onsets=[1.2])[d.id]
        assert not v.survives and v.reason == "no_onset_there"

    def test_an_onset_that_belongs_to_another_event_saves_nobody(self):
        d, bass = hit(1.0, **DRAFT), note(1.01, 1.5, 40)
        v = self.judge([("drums", d)], [bass], onsets=[1.0])[d.id]
        assert not v.survives and v.reason == "explained_by_another_event" and v.by == [bass.id]

    @pytest.mark.parametrize(("at", "stays"), [(1.0, False), (1.25, False), (2.0, True)])
    def test_a_consonant_inside_a_word_is_no_drum(self, at, stays):
        d, words = hit(at, **DRAFT), say("good morning", [1.0, 1.4])
        assert self.judge([("drums", d)], [words], onsets=[at])[d.id].survives is stays

    def test_words_that_the_better_recognizer_did_not_hear_never_survive(self):
        d = say("you", [1.0], **DRAFT)
        v = self.judge([("vocals", d)], [], onsets=[1.0])[d.id]
        assert not v.survives and v.reason == "words_not_confirmed"

    def test_without_a_better_recognizer_the_draft_is_all_there_is(self):
        d = say("hello there", [1.0, 1.5], **DRAFT)
        v = self.judge([("vocals", d)], [], transcribed=False)[d.id]
        assert v.survives and v.event.text == "hello there" and v.event.confidence == pytest.approx(0.4)


class TestWindows:
    """The second window begins at 6 s; everything before the cut at 9 s was settled by the first."""

    def go(self, before, fresh, cut=9.0):
        return continue_events([("t", e) for e in before], [("t", e) for e in fresh], round(cut * SR), SR)

    def test_before_the_cut_the_first_window_counts_and_after_it_the_second(self):
        first = [note(8, 8.5, 60), note(10, 10.5, 64)]
        second = [note(8, 8.5, 61), note(10.2, 10.5, 65)]
        got = self.go(first, second)
        assert {e.midi_pitch for _, e in got.after.values()} == {60, 65}
        assert got.why[first[1].id] == "not_heard_with_more_context"

    def test_the_same_event_keeps_its_id(self):
        old, new = note(10, 10.5), note(10.02, 11)
        got = self.go([old], [new])
        ((_, e),) = got.after.values()
        assert e.id == old.id and e.end_sec == 11 and got.ids[new.id] == old.id
        assert got.why[old.id] == "heard_again_with_more_context"

    @pytest.mark.parametrize(("first", "second"), [(8.99, 9.01), (9.01, 8.99), (8.97, 8.97), (9.02, 9.03)])
    def test_an_onset_right_at_the_cut_is_neither_doubled_nor_lost(self, first, second):
        got = self.go([hit(first)], [hit(second)])
        assert len(got.after) == 1

    def test_two_drums_struck_together_stay_two(self):
        got = self.go([hit(10, "kick"), hit(10, "hihat")], [hit(10.01, "hihat"), hit(10.01, "kick")])
        assert sorted(e.drum for _, e in got.after.values()) == ["hihat", "kick"]

    def test_a_long_event_grows_across_the_cut(self):
        old = chord(8, 11.9, "G")
        got = self.go([old], [chord(6.0, 14, "G")])
        ((_, e),) = got.after.values()
        assert (e.id, e.start_sec, e.end_sec) == (old.id, 8, 14) and got.why[old.id] == "continues"

    def test_a_chord_gives_way_to_the_next_one(self):
        got = self.go([chord(8, 11.9, "G")], [chord(6, 10, "Bm"), chord(10, 14, "D")])
        assert sorted((e.symbol, e.start_sec, e.end_sec) for _, e in got.after.values()) == [("Bm", 9, 10), ("D", 10, 14), ("G", 8, 9)]

    def test_a_locked_event_is_never_touched(self):
        old = chord(4, 8.98, "G", status="locked")
        got = self.go([old], [chord(6, 12, "G")])
        assert got.after[old.id][1] == old
        assert [(e.symbol, e.start_sec) for i, (_, e) in got.after.items() if i != old.id] == [("G", 9)]

    def test_a_sentence_across_the_cut_becomes_one_event_with_every_word_once(self):
        first = say("please listen carefully to the", [7.5, 8.0, 8.5, 9.1, 9.5])
        second = say("listen carefully to the second verse", [8.01, 8.52, 9.12, 9.5, 9.9, 10.4])
        got = self.go([first], [second])
        ((_, e),) = got.after.values()
        assert e.text == "please listen carefully to the second verse" and e.id == first.id
        assert (e.start_sec, e.end_sec) == (7.5, pytest.approx(10.7)) and got.retold == {first.id}

    @pytest.mark.parametrize(("first", "second"), [(8.84, 8.86), (8.86, 8.84), (8.84, 8.84), (8.86, 8.86)])
    def test_a_word_right_at_the_cut_is_neither_doubled_nor_lost(self, first, second):
        got = self.go([say("one two", [8.0, first])], [say("one two three", [8.0, second, 9.5])])
        assert " ".join(e.text for _, e in got.after.values()) == "one two three"

    def test_a_new_sentence_after_a_pause_stays_its_own(self):
        got = self.go([say("good morning", [6.5, 7.0])], [say("good morning", [6.5, 7.0]), say("hello again", [10, 10.5])])
        assert sorted(e.text for _, e in got.after.values()) == ["good morning", "hello again"]

    def test_words_the_second_window_no_longer_hears_go(self):
        first = say("listen to you", [8.0, 8.4, 10.0])
        got = self.go([first], [])
        ((_, e),) = got.after.values()
        assert e.text == "listen to" and got.why[first.id] == "not_heard_with_more_context"


def test_the_cut_falls_into_the_quietest_moment():
    x = tone(60, 6, 0.3)
    x[round(3.4 * SR) : round(3.55 * SR)] *= 0.01
    assert 3.4 * SR <= quiet_cut(x[None], round(1 * SR), round(5 * SR), SR) <= 3.55 * SR


def test_in_even_sound_the_cut_falls_into_the_middle():
    hum = 0.3 * np.sin(2 * np.pi * 220 * np.arange(6 * SR) / SR)
    for x in (hum, np.zeros(6 * SR)):
        assert quiet_cut(x[None], SR, 5 * SR, SR) / SR == pytest.approx(3, abs=0.3)
