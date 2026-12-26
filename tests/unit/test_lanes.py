import numpy as np
import pytest

from stemsight.dsp.notes import Note
from stemsight.separation.lanes import find_melody, split_melody
from tests.synth.audio import SR, chord_progression, note_sequence, stereo

CHORDS = {"Em": (52, 55, 59, 64), "G": (55, 59, 62, 67), "D": (50, 54, 57, 62), "A": (52, 57, 61, 64)}
TUNE = [(0.0, 0.45, 76), (0.5, 0.45, 79), (1.0, 0.95, 83), (2.0, 0.45, 79), (2.5, 0.45, 74), (3.25, 0.7, 71), (4.0, 0.9, 78), (5.0, 0.9, 74), (6.0, 0.45, 73), (6.5, 1.4, 76)]


def as_notes(items):
    return [Note(s, s + d, p, 90, 0.9, []) for s, d, p in items]


def chord_notes(names, sec=2.0):
    return [(i * sec, sec * 0.98, p) for i, n in enumerate(names) for p in CHORDS[n]]


def test_a_tune_over_chords_is_the_melody():
    notes = as_notes(TUNE) + as_notes(chord_notes(["Em", "G", "D", "A"]))
    picked = {(notes[i].start, notes[i].pitch) for i in find_melody(notes)}
    truth = {(s, p) for s, _, p in TUNE}
    assert len(picked & truth) >= 9 and len(picked - truth) <= 1


def test_plain_chords_have_no_melody():
    assert find_melody(as_notes(chord_notes(["Em", "G", "D", "A"] * 2))) == []


def test_chord_only_passage_after_a_tune_is_not_melody():
    notes = as_notes(TUNE) + as_notes(chord_notes(["Em", "G", "D", "A"] * 3))
    assert max(notes[i].start for i in find_melody(notes)) < 9


def test_a_solo_line_is_all_melody():
    assert len(find_melody(as_notes(TUNE))) == len(TUNE)


def test_too_little_to_judge():
    assert find_melody([]) == [] and find_melody(as_notes(TUNE[:2])) == []


@pytest.mark.parametrize("sr", [44100, 48000, 22050])
def test_split_isolates_the_tune_and_loses_nothing(sr):
    chords = chord_progression(["Em", "G", "D", "A"], 120, sr)[0]
    tune = note_sequence(TUNE, len(chords) / sr, sr)
    other = stereo(0.5 * (chords + tune))
    notes = as_notes(TUNE) + as_notes(chord_notes(["Em", "G", "D", "A"]))
    lead = find_melody(notes)
    melody, harmony = split_melody(other, [notes[i] for i in lead], [n for i, n in enumerate(notes) if i not in lead], sr)
    assert np.max(np.abs(melody.astype(np.float64) + harmony - other)) < 1e-6
    for got, truth in ((melody[0], 0.5 * tune), (harmony[0], 0.5 * chords)):
        error_db = 10 * np.log10(np.sum((got - truth) ** 2) / np.sum(truth**2))
        assert error_db < -8


def test_long_audio_is_split_in_blocks_without_seams():
    x = stereo(note_sequence([(i * 1.0, 0.95, 60 + i % 12) for i in range(100)], 101, 8000), 0.0)
    notes = as_notes([(i * 1.0, 0.95, 60 + i % 12) for i in range(100)])
    melody, harmony = split_melody(x, notes, [], 8000)
    assert np.max(np.abs(melody.astype(np.float64) + harmony - x)) < 1e-6
    assert np.sum(harmony**2) < 0.1 * np.sum(x**2)
