import numpy as np
import pytest

from stemsight.dsp.grid import BeatGrid
from stemsight.dsp.rhythm import BeatTrack, build_grid, track_beats_dsp
from tests.synth.audio import SR, chord_progression, click_track, drum_loop

BPMS = [60, 66.7, 75, 90, 100, 120, 128, 140, 160, 174, 180]


def check_beats(est, truth, tol=0.020):
    """Every true beat found within `tol`, and nothing extra between them."""
    inner = est[(est > truth[0] - 0.05) & (est < truth[-1] + 0.05)]
    assert len(inner) == len(truth), (len(inner), len(truth))
    assert np.max(np.abs(inner - truth)) <= tol


@pytest.mark.parametrize("bpm", BPMS)
def test_click_tempo_within_half_a_percent_and_beats_within_20ms(bpm):
    x, beats = click_track(bpm, 14)
    t = track_beats_dsp(x, SR)
    check_beats(t.beats, beats)
    grid = build_grid(t, len(x), SR)
    assert grid.bpm == pytest.approx(bpm, rel=0.005)


@pytest.mark.parametrize("bpm", [84, 110, 126, 150])
def test_drum_loop_tempo_and_bar_lines(bpm):
    x, hits = drum_loop(bpm, 6)
    grid = build_grid(track_beats_dsp(x, SR), len(x), SR)
    assert grid.bpm == pytest.approx(bpm, rel=0.005)
    assert grid.numerator == 4


@pytest.mark.parametrize("accent", [3, 4])
def test_time_signature_and_downbeats_follow_the_accents(accent):
    x, beats = click_track(110, 14, accent=accent)
    grid = build_grid(track_beats_dsp(x, SR), len(x), SR)
    assert grid.numerator == accent
    downs = grid.beats[grid.beat_numbers == 1]
    for b in beats[::accent]:
        assert np.min(np.abs(downs - b)) < 0.02


def test_chord_changes_mark_the_bar_lines_without_drums():
    x, truth = chord_progression(["Em", "G", "D", "A"] * 2, 100)
    grid = build_grid(track_beats_dsp(x, SR), len(x), SR)
    downs = grid.beats[grid.beat_numbers == 1]
    assert grid.numerator == 4
    for start, _, _ in truth[1:]:
        assert np.min(np.abs(downs - start)) < 0.05


@pytest.mark.parametrize("name", ["silence", "noise", "tone", "short"])
def test_audio_without_a_pulse_has_no_grid(name):
    n = 10 * SR
    x = {
        "silence": np.zeros(n),
        "noise": np.random.default_rng(0).standard_normal(n) * 0.1,
        "tone": 0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / SR),
        "short": click_track(120, 0.7)[0],
    }[name]
    assert track_beats_dsp(x, SR) is None


def test_irregular_impacts_are_not_mistaken_for_a_beat():
    from tests.synth.audio import noise_burst, place

    x = np.zeros(14 * SR)
    for t in (0.7, 1.13, 3.9, 4.4, 7.21, 9.95, 10.3, 12.8):
        place(x, noise_burst(0.1), t)
    assert track_beats_dsp(x, SR) is None


def test_local_tempo_follows_a_speed_change():
    beats = [0.1]
    while beats[-1] < 20:
        beats.append(beats[-1] + 60 / (100 + beats[-1]))  # 100 to 120 BPM
    grid = build_grid(type("T", (), dict(beats=np.array(beats), downbeats=np.array(beats[::4]), confidence=1.0))(), 20 * SR, SR)
    assert grid.local_bpm[2] == pytest.approx(100, rel=0.02)
    assert grid.local_bpm[-3] == pytest.approx(119, rel=0.02)


def grid_at(bpm=120, start=0.0, sec=8.0, meter=4, first_down=0):
    beats = np.arange(start, sec, 60 / bpm)
    return build_grid(type("T", (), dict(beats=beats, downbeats=beats[first_down::meter], confidence=1.0))(), int(sec * SR), SR)


def test_position_is_bar_beat_and_offset_from_the_16th_grid():
    g = grid_at()
    p = g.position(int(2.5 * SR))
    assert (p.bar, p.beat) == (2, 2.0) and p.grid_offset_ms == pytest.approx(0, abs=0.1)
    late = g.position(int(2.51 * SR))
    assert late.beat == 2.0 and late.grid_offset_ms == pytest.approx(10, abs=0.1)
    assert g.position(int(2.625 * SR)).beat == 2.25


def test_a_hit_just_before_the_bar_line_snaps_to_the_next_bar():
    p = grid_at().position(int(1.995 * SR))
    assert (p.bar, p.beat) == (2, 1.0) and p.grid_offset_ms == pytest.approx(-5, abs=0.1)


def test_pickup_beats_are_bar_zero():
    g = grid_at(first_down=1)
    assert g.position(0).bar == 0 and g.position(0).beat == 4.0
    assert g.position(int(0.5 * SR)).bar == 1


def test_grid_covers_the_whole_file_with_lower_confidence_where_extrapolated():
    beats = np.arange(4.0, 12.0, 0.5)
    g = build_grid(type("T", (), dict(beats=beats, downbeats=beats[::4], confidence=0.8))(), 16 * SR, SR)
    assert g.beats[0] < 0.5 and g.beats[-1] > 15.4
    assert g.confidence[0] < 0.4 < g.confidence[len(g.beats) // 2]
    assert g.bar_numbers.min() in (0, 1)


def test_one_wrong_downbeat_does_not_shift_every_later_bar():
    beats = np.arange(0, 32, 0.5)
    downs = np.sort(np.append(np.delete(beats[::4], 3), beats[13]))
    g = build_grid(type("T", (), dict(beats=beats, downbeats=downs, confidence=1.0))(), 32 * SR, SR)
    np.testing.assert_array_equal(g.beat_numbers[:64], np.tile([1, 2, 3, 4], 16))


def test_a_real_meter_shift_is_followed():
    beats = np.arange(0, 40, 0.5)
    downs = np.concatenate([beats[0:32:4], beats[34::4]])  # one extra half bar at beat 32
    g = build_grid(type("T", (), dict(beats=beats, downbeats=downs, confidence=1.0))(), 40 * SR, SR)
    assert g.beat_numbers[34] == 1 and g.beat_numbers[38] == 1


def test_grid_is_a_beatgrid():
    assert isinstance(grid_at(), BeatGrid)


def test_distance_to_the_nearest_place_for_a_hit():
    """120 BPM: a beat lasts 500 ms, so quarters fall every 125 ms and thirds every 167 ms."""
    x, _ = drum_loop(120, 4)
    grid = build_grid(track_beats_dsp(x, SR), len(x), SR)
    first = grid.beats[4]
    for after, distance in ((0, 0), (0.125, 0), (0.1667, 0), (0.375, 0), (0.05, 0.05), (0.21, 0.04)):
        assert grid.off_grid(first + after) == pytest.approx(distance, abs=0.006), after


@pytest.mark.parametrize("missed", [1, 2, 5])
def test_beats_missed_at_the_start_are_restored_despite_rounding(missed):
    """The first beat of a file sits at 0.000 s. Measured backwards it lands a hair before that, and still counts."""
    beats = np.arange(missed, 24) * 0.4286 - 0.004
    grid = build_grid(BeatTrack(beats, np.arange(4, 24, 4) * 0.4286 - 0.004, 1.0), int(23.5 * 0.4286 * 48000), 48000)
    assert len(grid.beats) == 24 and grid.beats[0] == 0
    assert (grid.bar_numbers[0], grid.beat_numbers[0]) == (1, 1)
    assert grid.bar_of(0) == 1


def test_a_file_that_starts_well_after_a_beat_does_not_get_one_at_zero():
    grid = build_grid(BeatTrack(0.35 + 0.5 * np.arange(20), 0.35 + 2.0 * np.arange(5), 1.0), 10 * 48000, 48000)
    assert grid.beats[0] == pytest.approx(0.35) and grid.bar_of(0) == 0
