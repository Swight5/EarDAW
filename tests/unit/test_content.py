import numpy as np
import pytest

from stemsight.engine.content import listen
from tests.synth.audio import SR, chord_progression, drum_loop, effect, place, song, tone
from tests.synth.speech import speech_at


def speech(sec=6.0):
    return speech_at("good morning everyone please listen carefully now", [0.3, 0.9, 1.5, 2.6, 3.2, 3.8, 4.8], sec)


def test_speech_then_music():
    x = np.concatenate([speech(8.0), chord_progression(["Em", "G", "D", "A"], 120)[0]])
    c = listen(x, SR)
    ((a, b),) = c.plain_spans()
    assert a == 0 and 4.8 <= b <= 8.5  # the last word ends at 5.3 s and the music starts at 8 s
    assert not c.is_musical(3.0) and c.is_musical(12.0)
    assert not c.music_near(1.0) and c.music_near(12.0)


@pytest.mark.parametrize("name", ["song", "drums", "chords"])
def test_music_is_musical_throughout(name):
    x = {"song": song().audio.mean(0), "drums": drum_loop(120, 4)[0], "chords": chord_progression(["Em", "G"], 120)[0]}[name]
    c = listen(x, SR)
    assert c.plain_spans() == [] and c.has_music and c.beds() == []


def test_a_sound_effect_inside_a_song_does_not_switch_music_off():
    x = song(sfx_at=None).audio.mean(0).copy()
    place(x, 1.5 * effect("burst"), 9.3)
    assert listen(x, SR).plain_spans() == []


def test_steady_noise_is_a_bed():
    x = 0.1 * np.random.default_rng(0).standard_normal(10 * SR)
    c = listen(x, SR)
    assert not c.has_music and c.plain_spans() == [(0.0, 10.0)]
    (bed,) = c.beds()
    assert (bed.start, bed.end) == (0.0, 10.0)
    assert bed.tags[0][0] in {"White noise", "Static", "Noise", "Pink noise"}


def test_one_unfamiliar_tone_may_still_be_a_note():
    assert listen(tone(69, 2.0), SR).plain_spans() == []


@pytest.mark.parametrize("n", [0, 100, SR])
def test_silence_and_short_audio(n):
    c = listen(np.zeros(n), SR)
    assert not c.has_music and c.plain_spans() == [] and c.beds() == []
