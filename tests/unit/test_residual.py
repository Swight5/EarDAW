import tracemalloc

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stemsight.audit.residual import TOLERANCE, Stems, compute_residual, energy_shares, null_test


def _noise(seed, ch=2, n=4096, amp=0.3):
    return (np.random.default_rng(seed).standard_normal((ch, n)) * amp).astype(np.float32)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10**6), k=st.integers(0, 6), ch=st.integers(1, 2), gain=st.floats(0, 3))
def test_any_stems_plus_residual_rebuild_the_mix(seed, k, ch, gain):
    mix = _noise(seed, ch)
    stems = {f"s{i}": _noise(seed + i + 1, ch) * np.float32(gain) for i in range(k)}
    r = compute_residual(mix, stems)
    assert r.dtype == np.float32
    assert null_test(mix, stems, r).passed


def test_residual_is_what_the_stems_missed():
    a, b = _noise(1), _noise(2)
    np.testing.assert_allclose(compute_residual(a + b, {"a": a}), b, atol=1e-6)


def test_no_stems_leaves_the_whole_mix_in_the_residual():
    mix = _noise(3)
    np.testing.assert_array_equal(compute_residual(mix, {}), mix)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10**6), k=st.integers(1, 5))
def test_projection_shares_sum_to_100(seed, k):
    mix = _noise(seed)
    stems = {f"s{i}": _noise(seed + i + 1) for i in range(k)}
    e = energy_shares(mix, stems, compute_residual(mix, stems))
    assert sum(e.per_stem_pct.values()) + e.residual_pct == pytest.approx(100, abs=1e-3)


def test_phase_inverted_stem_gets_a_negative_share():
    mix = _noise(5)
    stems = {"bad": -0.5 * mix}
    assert energy_shares(mix, stems, compute_residual(mix, stems)).per_stem_pct["bad"] == pytest.approx(-50, abs=0.01)


def test_digital_silence_has_no_percentages():
    z = np.zeros((2, 1000), np.float32)
    e = energy_shares(z, {"a": z}, compute_residual(z, {"a": z}))
    assert e.residual_pct is None and e.per_stem_pct["a"] is None and e.mix_energy == 0


def test_null_test_fails_when_a_stem_file_was_altered():
    mix, s = _noise(6), {"a": _noise(7)}
    r = compute_residual(mix, s)
    n = null_test(mix, {"a": s["a"] * np.float32(1.001)}, r)
    assert not n.passed and n.peak_error > TOLERANCE


@pytest.mark.parametrize("bad", [np.zeros((2, 99), np.float32), np.zeros((1, 4096), np.float32)])
def test_shape_mismatch_is_rejected_not_broadcast(bad):
    with pytest.raises(ValueError, match="shape"):
        compute_residual(_noise(1), {"bad": bad})


def test_non_finite_stem_is_rejected():
    s = _noise(1)
    s[0, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_residual(_noise(2), {"bad": s})


def test_tolerance_is_absolute_within_full_scale_and_relative_above_it():
    quiet = np.clip(_noise(8), -0.99, 0.99)
    assert null_test(quiet, {}, compute_residual(quiet, {})).tolerance == TOLERANCE
    hot = _noise(8) * np.float32(30000)  # float WAV written at integer scale
    s = {"a": _noise(9) * np.float32(30000)}
    assert null_test(hot, s, compute_residual(hot, s)).passed


def test_only_one_stem_is_in_memory_at_a_time():
    x = np.random.default_rng(0).standard_normal((2, 300_000)).astype(np.float32)
    names = [f"s{i}" for i in range(12)]
    tracemalloc.start()
    try:
        assert null_test(x, Stems(names, lambda name: x / 16), x * 0.25).passed
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 7 * x.nbytes, "twelve stems at once would be more"


def test_stems_that_are_read_on_demand():
    s = Stems(["a", "b"], lambda name: np.full((1, 2), ord(name), np.float32))
    assert list(s) == ["a", "b"] and len(s) == 2 and s["b"][0, 0] == 98 and "c" not in s
    with pytest.raises(KeyError):
        s["c"]
