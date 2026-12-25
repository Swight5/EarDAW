import numpy as np
import pytest

from stemsight.audit.coverage import event_coverage_pct, significant_regions, uncovered_regions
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
