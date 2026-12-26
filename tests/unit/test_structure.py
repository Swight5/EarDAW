import numpy as np
import pytest

from stemsight.dsp.rhythm import BeatTrack, build_grid
from stemsight.dsp.structure import find_sections
from tests.synth.audio import SR, chord_progression, drum_loop


def grid(bpm, sec):
    beats = np.arange(0, sec, 60 / bpm)
    return build_grid(BeatTrack(beats, beats[::4], 1.0), int(sec * SR), SR)


def part(kind, bpm=120):
    """Eight bars: "A" is quiet chords, "B" is other chords with drums, "Q" is silence."""
    x, _ = chord_progression(["Em", "G"] * 4 if kind == "A" else ["D", "A"] * 4, bpm)
    if kind == "B":
        d = drum_loop(bpm, 8)[0][: len(x)]
        x = 1.5 * x + d
    return 0 * x if kind == "Q" else 0.4 * x


def test_boundaries_and_repeats():
    x = np.concatenate([part(k) for k in "ABABA"])
    s = find_sections(x, SR, grid(120, len(x) / SR))
    assert [a.group for a in s] == ["A", "B", "A", "B", "A"]
    for i, a in enumerate(s):
        assert abs(a.start - 16 * i) <= 2.0  # within one bar
        assert (a.bar_start, a.bar_end) == (8 * i + 1, 8 * i + 8)


def test_sections_cover_everything_without_gaps():
    x = np.concatenate([part(k) for k in "AAB"])
    s = find_sections(x, SR, grid(120, len(x) / SR))
    assert s[0].start == 0 and s[-1].end == pytest.approx(len(x) / SR)
    assert all(a.end == b.start for a, b in zip(s[:-1], s[1:], strict=True))


def test_silence_is_labelled():
    x = np.concatenate([part("B"), part("Q"), part("B")])
    assert [a.label for a in find_sections(x, SR, None)].count("silence") == 1


def test_guessed_names_never_claim_much_confidence():
    x = np.concatenate([part(k) for k in "ABABA"])
    for a in find_sections(x, SR, grid(120, len(x) / SR)):
        assert a.label == "unknown" or a.confidence <= 0.5


@pytest.mark.parametrize("sec", [0.2, 1.0, 5.0])
def test_short_audio_is_one_section(sec):
    x = part("A")[: int(sec * SR)]
    (s,) = find_sections(x, SR, None)
    assert (s.start, s.end) == (0, pytest.approx(sec)) and s.bar_start is None


def test_empty_audio():
    assert find_sections(np.zeros(0), SR, None) == []
