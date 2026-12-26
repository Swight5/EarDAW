import numpy as np
import pytest

from stemsight.dsp.drums import classify_drums
from tests.synth.audio import (
    DRUMS,
    SR,
    drum_loop,
    drum_pattern,
    noise_burst,
    note_sequence,
    place,
    random_kit,
)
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


@pytest.mark.parametrize("seed", [3, 5, 7])
def test_notes_leaking_into_the_drum_stem_are_not_hits(seed):
    """Separation is never perfect. A hit must hold a fair share of what the whole mix does at that moment."""
    drums, truth = drum_pattern(random_kit(seed), 110, 2, seed=seed)
    beat = 60 / 110
    bass = note_sequence([(0.1 + i * beat / 2, 0.45 * beat, 36 + 5 * (i % 3)) for i in range(16)], len(drums) / SR, amp=0.4)
    leaky, mix = drums + 0.15 * bass, drums + bass
    assert macro_f1([(h.time, h.drum) for h in classify_drums(leaky, SR, mix)], truth, 0.03) >= 0.90
    extra = len(classify_drums(leaky, SR)) - len(classify_drums(leaky, SR, mix))
    assert extra >= 3  # so this test really had something to reject


def test_a_beat_with_no_rise_in_the_middle_of_the_spectrum():
    """Found on a real recording: a kick and snare strike while a steady 200 Hz tone hides everything around it."""
    t = np.arange(4 * SR) / SR
    x = 0.5 * np.sin(2 * np.pi * 200 * t)
    for i in range(4):
        n = np.arange(int(0.2 * SR)) / SR
        place(x, 0.5 * np.sin(2 * np.pi * 60 * n) * np.exp(-12 * n), 0.5 + i * 0.8)
        place(x, 0.3 * noise_burst(0.12) * np.exp(-30 * np.arange(int(0.12 * SR)) / SR), 0.5 + i * 0.8)
    kicks = [h for h in classify_drums(x, SR) if h.drum == "kick"]
    assert len(kicks) == 4 and all(np.isfinite(h.confidence) for h in kicks)


def test_silence_and_empty_audio():
    assert classify_drums(np.zeros(SR), SR) == []
    assert classify_drums(np.zeros(0), SR) == []
