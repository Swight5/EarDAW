import numpy as np
import pytest

from stemsight.models.vad import speech_regions
from tests.synth.audio import SR, chord_progression, drum_loop
from tests.synth.speech import speech_at


def test_finds_two_phrases():
    x = speech_at("good morning everyone please listen", [1.0, 1.4, 1.9, 5.0, 5.5], 8.0)
    regions = speech_regions(x, SR)
    assert len(regions) == 2
    (a0, a1), (b0, b1) = [(s / SR, e / SR) for s, e in regions]
    assert 0.6 <= a0 <= 1.05 and 2.0 <= a1 <= 3.2
    assert 4.6 <= b0 <= 5.05 and 5.6 <= b1 <= 6.8


def test_hears_speech_over_quiet_noise():
    x = speech_at("good morning everyone", [1.0, 1.5, 2.0], 4.0) + 0.005 * np.random.default_rng(0).standard_normal(4 * SR)
    (region,) = speech_regions(x, SR)
    assert region[0] / SR < 1.05


@pytest.mark.parametrize("name", ["silence", "noise", "drums", "chords", "tiny"])
def test_no_speech_where_there_is_none(name):
    x = {
        "silence": np.zeros(2 * SR),
        "noise": 0.1 * np.random.default_rng(0).standard_normal(3 * SR),
        "drums": drum_loop(120, 2)[0],
        "chords": chord_progression(["Em", "G"], 120)[0],
        "tiny": np.zeros(100),
    }[name]
    assert speech_regions(x, SR) == []


def test_regions_stay_inside_the_audio():
    x = speech_at("hello there", [0.0, 0.5], 1.0)
    for s, e in speech_regions(x, SR):
        assert 0 <= s < e <= len(x)
