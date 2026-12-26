import numpy as np
import pytest

from stemsight.audit.coverage import event_coverage_pct, ring_out, significant_regions, uncovered_regions
from tests.synth.audio import SR, noise_burst, place, stereo


def _burst(at=1.0, amp=0.4, sec=3.0):
    x = np.zeros(int(sec * SR))
    place(x, noise_burst(0.4, amp), at)
    return stereo(x)


def test_burst_is_found_within_50ms():
    b = _burst()
    (s, e, level), = significant_regions(b, b, SR)
    assert abs(s / SR - 1.0) < 0.05 and abs(e / SR - 1.4) < 0.05 and level > -40


def test_quiet_and_short_residuals_are_not_significant():
    assert significant_regions(_burst(amp=0.0003), _burst(), SR) == []
    x = np.zeros(SR)
    x[1000:1400] = 0.5  # 9 ms
    assert significant_regions(stereo(x), stereo(x), SR) == []


def test_residual_30db_below_a_loud_mix_is_masked():
    r = _burst(amp=0.005)
    loud = stereo(np.full(3 * SR, 0.5))
    assert significant_regions(r, loud, SR) == []


def test_coverage_counts_energy_not_time():
    b = _burst()
    assert event_coverage_pct(b, [(int(0.95 * SR), int(1.45 * SR))], SR) == pytest.approx(100, abs=0.1)
    assert event_coverage_pct(b, [], SR) == pytest.approx(0)
    assert 35 < event_coverage_pct(b, [(int(1.0 * SR), int(1.2 * SR))], SR) < 65
    assert event_coverage_pct(np.zeros_like(b), [], SR) is None


def test_uncovered_energy_is_reported_as_a_region():
    b = _burst()
    (s, e, _), = uncovered_regions(b, [], SR)
    assert abs(s / SR - 1.0) < 0.05 and abs(e / SR - 1.4) < 0.05
    assert uncovered_regions(b, [(int(0.9 * SR), int(1.5 * SR))], SR) == []


def _fading(sec=2.0, rt60=0.8, start=0.5, amp=0.4):
    t = np.arange(int(sec * SR)) / SR - start
    noise = np.random.default_rng(1).standard_normal(len(t))
    return stereo(amp * noise * np.where(t < 0, 0, 10 ** (-3 * np.maximum(t, 0) / rt60)))


@pytest.mark.parametrize("rt60", [0.2, 0.8, 2.5])
def test_a_fading_tail_belongs_to_the_event_before_it(rt60):
    x = _fading(4.0, rt60)
    event = [(int(0.5 * SR), int(0.6 * SR))]
    assert uncovered_regions(x, event, SR) or rt60 < 0.5
    spans = ring_out(x, event, SR)
    assert uncovered_regions(x, spans, SR) == [] and spans[0][0] == event[0][0]


def test_a_steady_sound_after_an_event_is_not_its_tail():
    x = stereo(0.2 * np.random.default_rng(1).standard_normal(3 * SR))
    (a, b), = ring_out(x, [(0, SR)], SR)
    assert a == 0 and b < 1.1 * SR


def test_a_new_sound_ends_the_tail():
    x = _fading(3.0, 1.0)
    x[:, int(1.2 * SR) : int(1.5 * SR)] += _burst(0.0, 0.3, 0.3)[:, : int(0.3 * SR)]
    spans = ring_out(x, [(int(0.5 * SR), int(0.6 * SR))], SR)
    assert spans[0][1] / SR == pytest.approx(1.2, abs=0.05)


def test_overlapping_events_become_one_stretch():
    x = _fading(3.0, 0.3)
    assert len(ring_out(x, [(SR // 2, SR), (SR // 4, SR // 2), (2 * SR, 2 * SR + 5)], SR)) == 2
    assert ring_out(x, [], SR) == []


def test_smear_just_before_a_loud_onset_belongs_to_it():
    """Separators spread a hit slightly ahead of itself."""
    x = _fading(2.0, 0.3, start=1.0)
    x[:, int(0.93 * SR) : SR] += 0.02 * stereo(np.random.default_rng(2).standard_normal(SR - int(0.93 * SR)))
    event = [(SR, int(1.5 * SR))]
    assert uncovered_regions(x, event, SR)
    (a, _), = ring_out(x, event, SR)
    assert a / SR == pytest.approx(0.93, abs=0.03) and uncovered_regions(x, ring_out(x, event, SR), SR) == []


def test_a_sound_well_before_an_onset_or_as_loud_is_not_its_smear():
    x = _fading(2.0, 0.3, start=1.0)
    x[:, int(0.6 * SR) : int(0.9 * SR)] += 0.05 * stereo(np.random.default_rng(2).standard_normal(int(0.9 * SR) - int(0.6 * SR)))
    (a, _), = ring_out(x, [(SR, int(1.5 * SR))], SR)
    assert a / SR > 0.89
    x[:, int(0.93 * SR) : SR] += 0.3 * stereo(np.random.default_rng(3).standard_normal(SR - int(0.93 * SR)))
    assert ring_out(x, [(SR, int(1.5 * SR))], SR)[0][0] >= 0.98 * SR
