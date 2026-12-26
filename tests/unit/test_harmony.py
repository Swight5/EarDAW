import numpy as np
import pytest

from stemsight.dsp.harmony import chord_symbol, find_chords, find_key
from stemsight.dsp.rhythm import BeatTrack, build_grid
from stemsight.schema import PITCH_CLASSES
from tests.synth.audio import SR, chord_progression, drum_loop, note_sequence, place, song, tone

ROOT = 60
QUALITIES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
}  # fmt: skip


def grid(bpm, sec):
    beats = np.arange(0, sec, 60 / bpm)
    return build_grid(BeatTrack(beats, beats[::4], 1.0), int(sec * SR), SR)


def held(intervals, root=ROOT, bass=None, sec=3.0, sr=SR):
    x = np.zeros(int(sec * sr))
    for i in intervals:
        place(x, tone(root + i, sec - 0.2, 0.12, sr=sr), 0.1, sr)
    low = np.zeros_like(x)
    place(low, tone((root if bass is None else bass) - 24, sec - 0.2, 0.25, 4, sr), 0.1, sr)
    return x, low


@pytest.mark.parametrize("bpm", [90, 120, 150])
def test_progression_is_all_correct_with_boundaries_within_a_beat(bpm):
    x, truth = chord_progression(["Em", "G", "D", "A"] * 2, bpm)
    g = grid(bpm, len(x) / SR)
    got = find_chords(x, SR, g)
    assert [c.symbol for c in got] == [t[2] for t in truth]
    for c, (start, end, _) in zip(got, truth, strict=True):
        assert abs(c.start - start) <= 60 / bpm and abs(c.end - end) <= 60 / bpm


def test_progression_without_a_beat_grid():
    x, truth = chord_progression(["Em", "G", "D", "A"], 100)
    got = find_chords(x, SR, None)
    assert [c.symbol for c in got] == [t[2] for t in truth]


def test_full_mix_with_drums_bass_and_an_unrelated_noise():
    s = song(120)
    got = find_chords(s.audio.mean(0), SR, grid(120, s.audio.shape[1] / SR), bass=s.stems["bass"].mean(0))
    assert [c.symbol for c in got] == [t[2] for t in s.chords]


@pytest.mark.parametrize("quality", QUALITIES)
@pytest.mark.parametrize("root", [48, 57, 66])
def test_every_quality(quality, root):
    x, low = held(QUALITIES[quality], root)
    (c,) = find_chords(x + low, SR, None, bass=low)
    assert (c.root, c.quality, c.bass) == (root % 12, quality, root % 12)


def test_slash_chord_names_the_bass():
    x, low = held(QUALITIES["maj"], 55, bass=59)
    (c,) = find_chords(x + low, SR, None, bass=low)
    assert c.symbol == "G/B" and c.root == 7 and c.bass == 11


def test_symbols():
    assert chord_symbol(4, "min", 4) == "Em"
    assert chord_symbol(0, "maj7", 0) == "Cmaj7"
    assert chord_symbol(9, "min7", 7) == "Am7/G"
    assert chord_symbol(None, "none", None) == "N"


@pytest.mark.parametrize("name", ["silence", "noise", "drums"])
def test_no_chords_are_invented(name):
    x = {
        "silence": np.zeros(4 * SR),
        "noise": 0.1 * np.random.default_rng(0).standard_normal(4 * SR),
        "drums": drum_loop(120, 2)[0],
    }[name]
    assert all(c.quality == "none" for c in find_chords(x, SR, None))


def test_a_gap_between_chords_is_not_filled_in():
    x = np.zeros(6 * SR)
    for at, root in ((0.0, 55), (4.0, 50)):
        for i in (0, 4, 7):
            place(x, tone(root + i, 1.9, 0.12), at)
    got = [c for c in find_chords(x, SR, None) if c.quality != "none"]
    assert [c.symbol for c in got] == ["G", "D"]
    assert got[0].end < 2.6 and got[1].start > 3.4


@pytest.mark.parametrize(
    "tonic, mode, triads",
    [
        (7, "major", [(55, 59, 62), (60, 64, 67), (62, 66, 69), (55, 59, 62)]),  # G C D G
        (9, "minor", [(57, 60, 64), (62, 65, 69), (64, 68, 71), (57, 60, 64)]),  # Am Dm E Am
        (1, "major", [(61, 65, 68), (66, 70, 73), (56, 60, 63), (61, 65, 68)]),  # C# F# G# C#
    ],
)
def test_key(tonic, mode, triads):
    x = note_sequence([(i * 1.0, 0.95, p) for i, t in enumerate(triads * 2) for p in t], 8.2, amp=0.12)
    k = find_key(x, SR)
    assert (k.tonic, k.mode) == (PITCH_CLASSES[tonic], mode) and k.confidence > 0


def test_no_key_for_noise_or_silence():
    assert find_key(np.zeros(4 * SR), SR) is None
    assert find_key(np.random.default_rng(0).standard_normal(4 * SR) * 0.1, SR) is None
