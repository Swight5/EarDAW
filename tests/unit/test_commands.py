"""A voice command needs a wake phrase, a quiet background and a known action. Everything else is only text."""

import pytest

from eardaw.live.commands import ARMED_SEC, Gate, action_of, without_wake
from tests.unit.test_reconcile import DRAFT, say


@pytest.fixture
def gate():
    return Gate("okay studio", kind="microphone")


def phrase(text, start=10.0, final=True):
    words = text.split()
    return say(text, [start + 0.3 * i for i in range(len(words))], **DRAFT).model_copy(update={"is_final": final})


CLEAR = {"music": 0.01, "snr_db": 30.0}


def test_a_wake_phrase_then_a_known_command_is_accepted(gate):
    gate.woke(10.9)
    got = gate.judge(phrase("Okay studio, stop listening."), **CLEAR)
    assert (got.accepted, got.action, got.by, got.text) == (True, "stop", "wake_phrase", "stop listening.")


@pytest.mark.parametrize("text", ["stop listening", "Okay studio, stop listening", "please stop now"])
def test_words_alone_never_do_anything(gate, text):
    assert gate.judge(phrase(text), **CLEAR) is None  # the wake phrase detector heard nothing, so not even a refusal


@pytest.mark.parametrize(
    ("facts", "reason"),
    [({"music": 0.4, "snr_db": 30.0}, "music_is_playing"), ({"music": 0.01, "snr_db": 4.0}, "voice_in_background")],
)
def test_speech_inside_music_or_background_is_refused(gate, facts, reason):
    gate.woke(10.9)
    got = gate.judge(phrase("Okay studio, stop listening."), **facts)
    assert not got.accepted and got.reason == reason and got.action is None and got.text is None


def test_a_wake_phrase_in_the_middle_of_talk_is_refused(gate):
    gate.woke(13.0)
    got = gate.judge(phrase("and then I told them all about it okay studio stop listening okay", 10.0), **CLEAR)
    assert not got.accepted and got.reason == "wake_phrase_not_at_start"


def test_a_file_can_never_give_commands():
    gate = Gate("okay studio", kind="file")
    gate.woke(10.9)
    gate.arm(10.0)
    got = gate.judge(phrase("Okay studio, stop listening."), **CLEAR)
    assert not got.accepted and got.reason == "not_a_microphone"


def test_the_enter_key_arms_the_next_phrase_only(gate):
    gate.arm(9.0)
    got = gate.judge(phrase("stop listening"), **CLEAR)
    assert got.accepted and got.by == "key" and got.action == "stop"
    assert gate.judge(phrase("stop listening", 12.0), **CLEAR) is None


def test_the_key_wears_off(gate):
    gate.arm(9.0)
    assert gate.judge(phrase("stop listening", 9.0 + ARMED_SEC + 0.5), **CLEAR) is None


def test_the_key_does_not_help_a_song(gate):
    gate.arm(9.0)
    assert gate.judge(phrase("stop listening"), music=0.5, snr_db=30.0).reason == "music_is_playing"


def test_the_wake_phrase_can_come_first_and_the_command_after_a_pause(gate):
    gate.woke(10.9)
    first = gate.judge(phrase("Okay studio."), **CLEAR)
    assert not first.accepted and first.reason == "waiting_for_the_command"
    assert gate.judge(phrase("Mark this moment.", 12.5), **CLEAR).action == "mark"


def test_unknown_requests_are_passed_on_as_text_without_an_action(gate):
    gate.woke(10.9)
    got = gate.judge(phrase("Okay studio, delete every file on this computer."), **CLEAR)
    assert not got.accepted and got.reason == "unknown_command" and got.action is None
    assert got.text == "delete every file on this computer."


def test_only_finished_phrases_count(gate):
    gate.woke(10.9)
    assert gate.judge(phrase("Okay studio, stop", final=False), **CLEAR) is None


@pytest.mark.parametrize(
    ("heard", "rest"),
    [
        ("OK Studio, stop listening.", "stop listening."), ("Okay, Studios.", ""), ("Okay studio stop", "stop"),
        ("O.K. studio. Mark this.", "Mark this."), ("stop listening", None), ("They stopped listening to the band", None),
    ],
)  # fmt: skip
def test_finding_the_wake_phrase_however_it_was_spelled(heard, rest):
    assert without_wake(heard, "okay studio") == rest


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("Stop.", "stop"), ("stop listening", "stop"), ("Please stop recording now", "stop"), ("mark this", "mark"), ("Mark that moment!", "mark"),
        ("don't stop", None), ("do not stop listening", None), ("stop the car", None), ("stop and delete everything", None), ("", None), ("bookmark this", None),
    ],
)  # fmt: skip
def test_the_few_known_commands(text, action):
    assert action_of(text) == action


class TestHolding:
    """In the studio the key stays down while somebody talks."""

    def test_it_never_wears_off(self, gate):
        gate.hold(9.0)
        assert gate.judge(phrase("stop listening", 9.0 + 5 * ARMED_SEC), **CLEAR).action == "stop"

    def test_letting_go_ends_it_even_before_the_phrase_was_understood(self, gate):
        gate.hold(9.0)
        gate.release(12.0)
        assert gate.judge(phrase("stop listening", 10.0), **CLEAR).action == "stop"
        gate.hold(20.0)
        gate.release(21.0)
        assert gate.judge(phrase("stop listening", 22.0), **CLEAR) is None

    def test_letting_go_of_nothing_does_nothing(self, gate):
        gate.release(3.0)
        gate.arm(9.0)
        gate.release(9.1)  # the Enter key is no key that is held
        assert gate.judge(phrase("stop listening", 11.0), **CLEAR).accepted

    def test_it_does_not_help_a_file_or_a_song(self, gate):
        gate.hold(9.0)
        assert gate.judge(phrase("stop listening"), music=0.5, snr_db=30.0).reason == "music_is_playing"
