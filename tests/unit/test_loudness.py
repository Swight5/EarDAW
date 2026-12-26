import numpy as np
import pytest

from stemsight.dsp.loudness import (
    crest_db,
    integrated_lufs,
    loudness_range,
    noise_floor_dbfs,
    rms_dbfs,
    true_peak_dbtp,
)


def sine(hz, dbfs, sec, sr, phase=0.0):
    x = 10 ** (dbfs / 20) * np.sin(2 * np.pi * hz * np.arange(int(sec * sr)) / sr + phase)
    return np.stack([x, x]).astype(np.float32)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
@pytest.mark.parametrize("level", [-23.0, -33.0])
def test_ebu_tech_3341_reference_tone(sr, level):
    assert integrated_lufs(sine(1000, level, 5, sr), sr) == pytest.approx(level, abs=0.1)


def test_ebu_tech_3342_loudness_range():
    x = np.concatenate([sine(1000, -20, 20, 48000), sine(1000, -30, 20, 48000)], axis=1)
    assert loudness_range(x, 48000) == pytest.approx(10, abs=1)


def test_true_peak_sees_between_the_samples():
    x = sine(12000, 0, 1, 48000, phase=np.pi / 4)  # every sample is at 0.707, the wave peaks at 1.0
    assert 20 * np.log10(np.abs(x).max()) == pytest.approx(-3.01, abs=0.01)
    assert true_peak_dbtp(x, 48000) == pytest.approx(0, abs=0.2)


def test_true_peak_is_never_below_the_sample_peak():
    x = np.random.default_rng(0).standard_normal((2, 48000)).astype(np.float32) * 0.2
    assert true_peak_dbtp(x, 48000) >= 20 * np.log10(np.abs(x).max()) - 1e-6


def test_silence_and_very_short_audio_have_no_loudness():
    assert integrated_lufs(np.zeros((2, 48000), np.float32), 48000) is None
    assert integrated_lufs(sine(1000, -20, 0.2, 48000), 48000) is None
    assert loudness_range(sine(1000, -20, 2, 48000), 48000) is None
    assert rms_dbfs(np.zeros((2, 100), np.float32)) is None
    assert crest_db(np.zeros((2, 100), np.float32)) is None
    assert true_peak_dbtp(np.zeros((2, 0), np.float32), 48000) is None


def test_rms_and_crest_of_a_sine():
    x = sine(1000, -6, 1, 48000)
    assert rms_dbfs(x) == pytest.approx(-9.03, abs=0.02)
    assert crest_db(x) == pytest.approx(3.01, abs=0.02)


def test_noise_floor_ignores_the_loud_parts():
    sr = 44100
    x = 10 ** (-52 / 20) * np.random.default_rng(1).standard_normal(8 * sr)
    x[2 * sr : 5 * sr] += 0.3 * np.sin(2 * np.pi * 300 * np.arange(3 * sr) / sr)
    assert noise_floor_dbfs(x[None], sr) == pytest.approx(-52, abs=1)


def test_more_than_five_channels_are_measured_without_crashing():
    x = np.repeat(sine(1000, -23, 2, 48000), 4, axis=0)
    assert integrated_lufs(x, 48000) is not None
