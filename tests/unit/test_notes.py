import numpy as np
import pytest

from stemsight.dsp.notes import transcribe
from tests.synth.audio import SR, midi_hz, note_sequence, place, tone
from tests.synth.score import f1


def onsets(notes):
    return [(n.start, n.pitch) for n in notes]


def melody(pitches, step, dur, start=0.3):
    return [(start + i * step, dur, p) for i, p in enumerate(pitches)]


SCALE = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]
CASES = {
    "scale": melody(SCALE, 0.3, 0.28),
    "leaps": melody([55, 72, 48, 79, 60, 84, 52, 67], 0.4, 0.36),
    "fast run": melody([64, 67, 71, 76, 79, 76, 71, 67] * 3, 0.107, 0.1),
    "repeated note": melody([64] * 10, 0.25, 0.22),
    "bass line": melody([28, 28, 35, 33, 31, 40, 38, 28], 0.4, 0.36),
    "chords": [(0.3 + i * 0.6, 0.55, p) for i, c in enumerate([(52, 55, 59), (55, 59, 62), (50, 54, 57), (57, 61, 64)]) for p in c],
    "octaves": [(0.3 + i * 0.5, 0.45, p) for i, c in enumerate([(48, 60), (50, 62), (52, 64), (53, 65)]) for p in c],
}


@pytest.mark.parametrize("name", CASES)
def test_onset_f1_with_exact_pitch(name):
    truth = CASES[name]
    x = note_sequence(truth, max(s + d for s, d, _ in truth) + 0.5, amp=0.15)
    assert f1(onsets(transcribe(x, SR)), [(s, p) for s, _, p in truth]) >= 0.90


def test_onsets_are_sharp_and_lengths_are_right():
    truth = CASES["scale"]
    notes = transcribe(note_sequence(truth, 5.2), SR)
    for (start, dur, pitch), n in zip(truth, notes, strict=True):
        assert n.pitch == pitch
        assert abs(n.start - start) < 0.015
        assert abs((n.end - n.start) - dur) < 0.08


@pytest.mark.parametrize("sr", [48000, 22050, 16000])
def test_any_sample_rate(sr):
    truth = CASES["scale"][:6]
    x = note_sequence(truth, 2.5, sr=sr)
    assert f1(onsets(transcribe(x, sr)), [(s, p) for s, _, p in truth]) >= 0.90


@pytest.mark.parametrize("pitch", [40, 55, 64, 76])
@pytest.mark.parametrize("bend", [1.0, -1.0, 2.0])
def test_bend_is_followed_within_25_cents(pitch, bend):
    dur = 1.2
    x = np.zeros(2 * SR)
    place(x, tone(pitch, dur, 0.25, bend_semitones=bend), 0.3)
    notes = transcribe(x, SR)
    assert len(notes) == 1, [(n.start, n.end, n.pitch) for n in notes]
    n = notes[0]
    assert n.bends
    t = np.arange(0.1, dur - 0.15, 0.05)
    got = np.interp(t, [b[0] for b in n.bends], [b[1] for b in n.bends]) + 100 * (n.pitch - pitch)
    truth = 100 * bend * (t + 0.3 - n.start) / dur
    assert np.max(np.abs(got - truth)) <= 25


def test_vibrato_depth_and_rate():
    t = np.arange(int(1.5 * SR)) / SR
    f = midi_hz(69) * 2 ** (0.5 * np.sin(2 * np.pi * 5 * t) / 12)  # 50 cents deep, 5 Hz
    x = np.zeros(2 * SR)
    place(x, 0.2 * sum(np.sin(k * 2 * np.pi * np.cumsum(f) / SR) / k for k in (1, 2, 3)), 0.2)
    (n,) = transcribe(x, SR)
    ts = np.arange(0.1, 1.35, 0.01)
    c = np.interp(ts, [b[0] for b in n.bends], [b[1] for b in n.bends])
    assert 35 < np.ptp(c) / 2 < 60
    assert np.sum(np.diff(np.sign(c - c.mean())) != 0) == pytest.approx(2 * 5 * 1.25, abs=2)


def test_steady_notes_report_no_bends():
    for n in transcribe(note_sequence(CASES["chords"], 3.0, amp=0.15), SR):
        assert n.bends == []


def test_louder_notes_get_higher_velocity():
    x = np.zeros(3 * SR)
    for i, a in enumerate((0.03, 0.1, 0.3)):
        place(x, tone(64, 0.5, a), 0.3 + i * 0.8)
    v = [n.velocity for n in transcribe(x, SR)]
    assert len(v) == 3 and v == sorted(v) and v[2] - v[0] > 25


@pytest.mark.parametrize("name", ["silence", "noise", "empty", "tiny"])
def test_nothing_is_invented(name):
    x = {
        "silence": np.zeros(2 * SR),
        "noise": 0.1 * np.random.default_rng(0).standard_normal(3 * SR),
        "empty": np.zeros(0),
        "tiny": np.ones(10) * 0.1,
    }[name]
    assert transcribe(x, SR) == []


def test_long_audio_has_no_seams_between_model_windows():
    truth = melody([60, 64, 67, 72] * 15, 0.25, 0.23)
    notes = transcribe(note_sequence(truth, 16), SR)
    assert f1(onsets(notes), [(s, p) for s, _, p in truth]) >= 0.95


def test_a_held_note_across_model_windows_is_one_note():
    x = np.zeros(8 * SR)
    t = np.arange(6 * SR) / SR
    place(x, 0.2 * sum(np.sin(2 * np.pi * 220 * k * t) / k for k in (1, 2, 3)) * np.minimum(1, t * 50), 0.5)
    (n,) = transcribe(x, SR)
    assert n.pitch == 57 and n.end - n.start == pytest.approx(6, abs=0.15)


def test_pitch_range_can_be_limited():
    x = note_sequence(CASES["octaves"], 2.8, amp=0.15)
    assert all(n.pitch < 60 for n in transcribe(x, SR, high=59))


def test_a_repeated_note_is_counted_once_after_rough_separation(tmp_path):
    """The fast separator lets a hint of each bass note sound just before its attack."""
    from stemsight.plugins import AudioBuffer, PluginContext
    from stemsight.plugins.registry import discover
    from tests.synth.audio import song

    s = song(120, sfx_at=None)
    separator = discover(entry_points=False, user_dir=None).get("separators", "dsp_hpss")()
    stem = separator.separate(AudioBuffer(s.audio, SR), PluginContext("cpu", tmp_path))["bass"].samples.mean(0)
    starts: dict[int, list[float]] = {}
    for n in transcribe(stem, SR, high=67):
        starts.setdefault(n.pitch, []).append(n.start)
    assert {p for p, t in starts.items() if len(t) > 1} == {40, 31, 38, 33}
    assert all(b - a > 0.07 for t in starts.values() for a, b in zip(t, t[1:], strict=False))
