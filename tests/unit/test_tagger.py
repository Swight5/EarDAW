import numpy as np
import pytest

from stemsight.models import tagger
from tests.synth.audio import SR, chord_progression, drum_loop
from tests.synth.speech import speech_at


def best(x, sr=SR):
    _, p = tagger.scores(x, sr)
    return tagger.LABELS[int(np.argmax(p.max(0)))]


def test_one_row_of_scores_per_window():
    starts, p = tagger.scores(np.random.default_rng(0).standard_normal(5 * SR) * 0.1, SR, window=2, hop=1)
    np.testing.assert_allclose(starts, [0, 1, 2, 3])
    assert p.shape == (4, 527) and p.min() >= 0 and p.max() <= 1


def test_every_sample_is_inside_some_window():
    starts, p = tagger.scores(np.ones(int(5.7 * SR)) * 0.1, SR, window=2, hop=1)
    assert starts[-1] + 2 == pytest.approx(5.7) and len(p) == len(starts)


def test_names_noise_drums_music_and_speech():
    assert best(0.1 * np.random.default_rng(0).standard_normal(2 * SR)) in {"White noise", "Static", "Noise"}
    assert best(drum_loop(120, 4)[0]) in {"Drum machine", "Drum", "Drum kit", "Music"}
    _, p = tagger.scores(chord_progression(["Em", "G", "D", "A"], 120)[0], SR)
    assert tagger.group(p, "music").max() > 0.3 > tagger.group(p, "voice").max()


def test_hears_speech():
    x = speech_at("hello world this is a test", [0.2, 0.8, 1.4, 1.8, 2.1, 2.4], 3.2)
    _, p = tagger.scores(x, SR)
    assert tagger.group(p, "voice").max() > 0.4


def test_quiet_sounds_get_the_same_answer():
    x = drum_loop(120, 2)[0]
    _, loud = tagger.scores(x, SR)
    _, quiet = tagger.scores(0.01 * x, SR)
    np.testing.assert_allclose(loud, quiet, atol=0.02)


@pytest.mark.parametrize("n", [0, 1, 400, 4000])
def test_silent_and_tiny_clips(n):
    _, p = tagger.scores(np.zeros(n), SR)
    assert p.shape == (1, 527) and not p.any()
    assert np.isfinite(tagger.scores(np.ones(n) * 0.1, SR)[1]).all()
