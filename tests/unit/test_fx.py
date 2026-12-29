import time
import tracemalloc

import numpy as np
import pytest

from stemsight.dsp.fx import (
    eq_balance,
    fx_profile,
    pan,
    rt60,
    spectral_centroid,
    thd,
    transient_sharpness,
    width,
)
from tests.synth.audio import (
    SR,
    click_track,
    drum_loop,
    hihat,
    kick,
    noise_burst,
    place,
    reverb_tail,
    snare,
    stereo,
    tone,
)

T = np.arange(3 * SR) / SR


def sine(hz, amp=0.3):
    return amp * np.sin(2 * np.pi * hz * T)


def hits_in_a_room(rt, seed, source=hihat, count=4):
    """Dry hits convolved with exponentially decaying noise of an exact RT60.

    The source must die away faster than the room. A snare rings for 0.31 s by itself, so in a 0.3 s
    room the sound really does last longer than the room's RT60.
    """
    from scipy.signal import fftconvolve

    gap = rt * 1.1 + 0.4
    dry = np.zeros(int(count * gap * SR))
    for i in range(count):
        place(dry, source(), i * gap)
    t = np.arange(int(rt * 1.3 * SR)) / SR
    ir = np.random.default_rng(seed).standard_normal(len(t)) * 10 ** (-3 * t / rt)
    ir /= np.sqrt(np.sum(ir**2))
    wet = fftconvolve(dry, ir)[: len(dry)]
    return wet / np.max(np.abs(wet)) * 0.7


@pytest.mark.parametrize("rt", [0.3, 0.8, 2.0])
def test_rt60_of_a_pure_decay(rt):
    m = rt60(reverb_tail(rt), SR)
    assert m.value == pytest.approx(rt, rel=0.15) and m.confidence > 0


@pytest.mark.parametrize("rt", [0.3, 0.8, 2.0])
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("floor_db", [None, -55])
def test_rt60_of_hits_in_a_room_even_with_background_noise(rt, seed, floor_db):
    x = hits_in_a_room(rt, seed)
    if floor_db is not None:
        x = x + 10 ** (floor_db / 20) * np.random.default_rng(99).standard_normal(len(x))
    assert rt60(x, SR).value == pytest.approx(rt, rel=0.15)


@pytest.mark.parametrize("rt", [0.8, 2.0])
def test_rt60_of_a_snare_in_a_larger_room(rt):
    assert rt60(hits_in_a_room(rt, 3, snare), SR).value == pytest.approx(rt, rel=0.15)


def test_rt60_follows_the_fastest_decay_because_the_room_cannot_ring_longer():
    x = np.zeros(6 * SR)
    for i in range(6):
        place(x, kick() if i % 2 else hihat(), i)
    assert rt60(x, SR).value < 0.15  # the dry hi-hat proves the room is dry


def test_rt60_is_null_when_nothing_decays_freely():
    assert rt60(sine(440), SR).value is None
    assert rt60(np.random.default_rng(0).standard_normal(3 * SR) * 0.1, SR).value is None
    assert rt60(np.zeros(SR), SR).value is None


def test_thd_of_known_harmonics():
    x = sine(220, 0.3) + sine(440, 0.03) + sine(660, 0.015)
    m = thd(x, SR)
    assert m.value == pytest.approx(np.hypot(0.1, 0.05), rel=0.03) and m.confidence > 0.5
    assert thd(sine(220), SR).value < 0.002


def test_thd_is_null_for_chords_noise_and_drums():
    assert thd(sine(220) + sine(277.18) + sine(329.63), SR).value is None
    assert thd(np.random.default_rng(0).standard_normal(SR), SR).value is None
    assert thd(drum_loop(120, 2)[0], SR).value is None


@pytest.mark.parametrize("hz, band", [(40, "sub"), (120, "low"), (1000, "mid"), (9000, "high")])
def test_eq_balance_puts_energy_in_the_right_band(hz, band):
    b = eq_balance(sine(hz), SR)
    assert getattr(b, band).value > 0.99
    assert sum(getattr(b, k).value for k in ("sub", "low", "mid", "high")) == pytest.approx(1, abs=1e-6)


def test_width_and_pan():
    a, b = np.random.default_rng(0).standard_normal((2, SR))
    assert width(np.stack([a, a])).value == pytest.approx(0, abs=1e-9)
    assert width(np.stack([a, -a])).value == pytest.approx(1)
    assert width(np.stack([a, b])).value == pytest.approx(0.5, abs=0.02)
    assert width(a[None]).value is None  # mono has no width to measure
    assert pan(np.stack([a, 0 * a])).value == pytest.approx(-1)
    assert pan(np.stack([0 * a, a])).value == pytest.approx(1)
    assert pan(np.stack([a, a])).value == pytest.approx(0, abs=1e-9)


def test_centroid_of_a_tone():
    assert spectral_centroid(sine(1000), SR).value == pytest.approx(1000, rel=0.02)


def test_transient_sharpness_orders_clicks_above_slow_swells():
    click, _ = click_track(120, 4)
    swell = np.zeros(4 * SR)
    for i in range(4):
        n = int(0.8 * SR)
        place(swell, np.sin(np.pi * np.arange(n) / n) ** 2 * 0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / SR), i)
    sharp, slow = transient_sharpness(click, SR), transient_sharpness(swell, SR)
    assert sharp.value > 20
    assert slow.value is None or slow.value < 8


def test_profile_has_every_field_and_survives_silence_and_mono():
    p = fx_profile(stereo(drum_loop(120, 2)[0]), SR)
    assert p.integrated_lufs.value is not None and p.rms_dbfs.confidence > 0
    q = fx_profile(np.zeros((2, SR), np.float32), SR)
    assert q.rms_dbfs.value is None and q.eq_balance.low.value is None and q.rt60_sec.value is None
    assert fx_profile(tone(60, 1.0)[None].astype(np.float32), SR).stereo_width.value is None


def test_profile_of_one_short_hit_does_not_crash():
    for hit in (kick(), hihat(), noise_burst(0.05)):
        fx_profile(stereo(hit), SR)


def test_a_peak_at_the_very_top_of_the_spectrum_does_not_crash():
    x = np.tile(np.array([0.5, -0.5], np.float32), 5 * SR)[None]
    assert thd(x, SR).value is None and fx_profile(x, SR).rms_dbfs.value == pytest.approx(-6.02, abs=0.01)


class TestLongRecordings:
    """Half an hour has to be measurable in minutes, and without many copies of it in memory."""

    @staticmethod
    def drops(minutes):
        t = np.arange(round(minutes * 60 * 8000)) / 8000
        return (0.5 * np.random.default_rng(1).standard_normal(len(t)) * np.exp(-(t % 0.5) * 12)).astype(np.float32)[None]

    @pytest.mark.parametrize("measure", [rt60, transient_sharpness])
    def test_time_grows_with_length_and_not_with_its_square(self, measure):
        def took(x):
            best = 1e9
            for _ in range(3):
                begin = time.process_time()
                measure(x, 8000)
                best = min(best, time.process_time() - begin)
            return best

        measure(self.drops(0.1), 8000)  # the first call loads libraries
        assert took(self.drops(12)) < 8 * took(self.drops(3)), "four times the length may not take sixteen times as long"

    def test_memory(self):
        x = np.tile(self.drops(2), (2, 6))[:, : 120 * SR]
        tracemalloc.start()
        try:
            fx_profile(x, SR)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 5.5 * x.nbytes
