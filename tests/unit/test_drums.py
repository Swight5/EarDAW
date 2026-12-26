import numpy as np
import pytest

from stemsight.dsp.drums import classify_drums
from tests.synth.audio import DRUMS, SR, drum_loop, drum_pattern, noise_burst, place, random_kit
from tests.synth.score import f1, macro_f1


def found(x, sr=SR):
    return [(h.time, h.drum) for h in classify_drums(x, sr)]


@pytest.mark.parametrize("bpm", [80, 120, 160])
def test_loop_with_fill(bpm):
    x, truth = drum_loop(bpm, 4, fill=True)
    assert macro_f1(found(x), truth, 0.03) >= 0.90


@pytest.mark.parametrize("seed", range(12))
def test_kits_the_rules_were_not_written_for(seed):
    """Kick, snare and hat overlap here, as they do in real beats."""
    x, truth = drum_pattern(random_kit(seed), [84, 100, 124, 140][seed % 4], seed=seed)
    assert macro_f1(found(x), truth, 0.03) >= 0.80, sorted(found(x))


def test_average_over_unseen_kits_is_at_least_090():
    scores = []
    for seed in range(100, 124):
        x, truth = drum_pattern(random_kit(seed), 90 + 3 * (seed % 20), 2, seed=seed)
        scores.append(macro_f1(found(x), truth, 0.03))
    assert np.mean(scores) >= 0.90, np.round(scores, 2)


@pytest.mark.parametrize("name", DRUMS)
def test_each_drum_alone(name):
    x = np.zeros(4 * SR)
    for i in range(3):
        place(x, DRUMS[name](), 0.2 + i * 1.2)
    assert f1(found(x), [(0.2 + i * 1.2, name) for i in range(3)], 0.02) == 1.0


@pytest.mark.parametrize("sr", [48000, 22050])
def test_other_sample_rates(sr):
    x, truth = drum_loop(120, 2, sr=sr)
    assert macro_f1(found(x, sr), truth, 0.03) >= 0.90


def test_velocity_follows_loudness():
    x = np.zeros(3 * SR)
    for i, a in enumerate((0.2, 0.5, 1.0)):
        place(x, a * DRUMS["snare"](), 0.2 + i * 0.8)
    v = [h.velocity for h in classify_drums(x, SR)]
    assert len(v) == 3 and v[0] + 20 < v[1] < v[2] - 10


def test_steady_noise_is_not_a_drum():
    x = np.zeros(3 * SR)
    place(x, noise_burst(0.8), 1.0)  # flat-topped, so it does not decay the way a struck object does
    assert [h.drum for h in classify_drums(x, SR) if h.drum != "other"] == []


def test_silence_and_empty_audio():
    assert classify_drums(np.zeros(SR), SR) == []
    assert classify_drums(np.zeros(0), SR) == []
