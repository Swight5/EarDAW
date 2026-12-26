import numpy as np
import pytest

from stemsight.dsp.prosody import emphasis, measure_prosody, voice_mode
from tests.synth.voice import glide, sung, syllables

SR = 44100


@pytest.mark.parametrize("slope", [-12, -4, 4, 12])
@pytest.mark.parametrize("start", [45, 57])
def test_pitch_slope_within_10_percent(slope, start):
    p = measure_prosody(glide(1.2, start, slope), SR)
    assert p.pitch_slope_st_per_sec.value == pytest.approx(slope, rel=0.10)
    assert p.pitch_slope_st_per_sec.confidence > 0.5


def test_level_pitch_has_no_slope():
    p = measure_prosody(glide(1.2, 50, 0), SR)
    assert abs(p.pitch_slope_st_per_sec.value) < 0.4
    assert p.pitch_median_hz.value == pytest.approx(440 * 2 ** ((50 - 69) / 12), rel=0.01)
    assert p.voiced_ratio.value > 0.9


def test_pitch_range():
    p = measure_prosody(glide(1.5, 48, 6), SR)
    assert p.pitch_range_st.value == pytest.approx(0.9 * 9, rel=0.12)  # 5th to 95th percentile of a 9 semitone glide


@pytest.mark.parametrize("rate", [3, 4, 5.5])
def test_syllable_rate(rate):
    p = measure_prosody(syllables(rate, 3), SR)
    assert p.syllable_rate_hz.value == pytest.approx(rate, rel=0.12)


def test_speaking_rate_counts_words_over_the_time_spoken():
    p = measure_prosody(syllables(4, 3), SR, words=[(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (2.5, 3.0)])
    assert p.speaking_rate_wpm.value == pytest.approx(4 / 3 * 60, rel=0.01)
    assert measure_prosody(syllables(4, 3), SR).speaking_rate_wpm.value is None


def test_loudness_contour_follows_the_envelope():
    x = glide(2.0, 50, 0)
    x[SR:] *= 0.1
    c = measure_prosody(x, SR).rms_contour
    assert c.hop_sec == 0.05 and len(c.values_dbfs) == 40
    assert np.mean(c.values_dbfs[4:18]) - np.mean(c.values_dbfs[24:38]) == pytest.approx(20, abs=1)


@pytest.mark.parametrize("name", ["silence", "noise", "tiny"])
def test_unvoiced_audio_has_no_pitch(name):
    x = {"silence": np.zeros(SR), "noise": 0.1 * np.random.default_rng(0).standard_normal(SR), "tiny": np.zeros(40)}[name]
    p = measure_prosody(x, SR)
    assert p.pitch_slope_st_per_sec.value is None and p.pitch_median_hz.value is None
    assert all(np.isfinite(p.rms_contour.values_dbfs))


def test_singing_and_speaking_are_told_apart():
    assert voice_mode(sung([57, 60, 64, 62, 57], 0.6), SR)[0] == "sung"
    assert voice_mode(syllables(4, 3), SR)[0] == "spoken"
    assert voice_mode(np.zeros(SR), SR)[0] == "unknown"


def test_emphasis_is_highest_for_the_loud_high_long_word():
    x = np.concatenate([0.3 * glide(0.3, 48, 0), glide(0.55, 54, 0), 0.3 * glide(0.3, 48, 0), 0.3 * glide(0.3, 47, 0)])
    e = emphasis(x, SR, [(0.0, 0.3), (0.3, 0.85), (0.85, 1.15), (1.15, 1.45)])
    v = [m.value for m in e]
    assert np.argmax(v) == 1 and v[1] > 0.7 and max(v[0], v[2], v[3]) < 0.5
    assert all(0 <= a <= 1 for a in v)


def test_one_word_has_no_emphasis_to_compare():
    assert emphasis(glide(0.5, 50, 0), SR, [(0, 0.5)])[0].value is None
