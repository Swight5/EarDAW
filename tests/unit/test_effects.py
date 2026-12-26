import numpy as np
import pytest

from stemsight.dsp.effects import find_effects, take_out
from tests.synth.audio import SR, chord_progression, effect, place, song

BPM = 120
SONG = song(BPM, sfx_at=None)
KNOWN = sorted({round(t, 4) for t, *_ in SONG.chords} | {round(t, 4) for t, _ in SONG.drums} | {round(b * 0.5, 4) for b in range(32)})


def with_effect(name, at, gain=1.0, split=None):
    """The song's stems with an effect added to one or several of them. Returns stems, mix and the effect alone."""
    fx = np.zeros(SONG.audio.shape[1])
    place(fx, gain * effect(name), at)
    stems = {k: v.copy() for k, v in SONG.stems.items()}
    for stem, share in (split or {"other": 1.0}).items():
        stems[stem] = (stems.get(stem, 0 * SONG.audio) + share * fx).astype(np.float32)
    return stems, sum(stems.values()), fx


def audible_end(fx, music):
    """Last moment the effect is within 26 dB of its own peak and 14 dB of the music."""
    hop = SR // 50
    a, b = [np.array([np.mean(x[i : i + hop] ** 2) for i in range(0, len(x) - hop, hop)]) for x in (fx, music)]
    return (np.flatnonzero((a > 10**-2.6 * a.max()) & (a > 10**-1.4 * b))[-1] + 1) * hop / SR


def found(stems, mix, known=KNOWN):
    return find_effects(stems, mix, SR, known)


@pytest.mark.parametrize("name", ["burst", "laser", "boom", "crackle"])
@pytest.mark.parametrize("at", [2.13, 9.3, 12.62])
def test_unknown_sound_is_found_within_50_ms(name, at):
    stems, mix, fx = with_effect(name, at)
    (e,) = found(stems, mix)
    assert e.start == pytest.approx(at, abs=0.05)
    assert e.end == pytest.approx(audible_end(fx, mix[0] - fx), abs=0.3)
    assert not e.tonal


@pytest.mark.parametrize(
    "split",
    [{"drums": 1.0}, {"other": 0.5, "vocals": 0.3, "residual": 0.2}, {"residual": 1.0}, {"bass": 0.4, "drums": 0.6}],
    ids=["all in drums", "spread out", "in the residual", "bass and drums"],
)
def test_one_event_however_the_separator_splits_it(split):
    stems, mix, _ = with_effect("burst", 9.3, split=split)
    (e,) = found(stems, mix)
    assert e.start == pytest.approx(9.3, abs=0.05)


@pytest.mark.parametrize("name", ["burst", "laser", "boom"])
def test_a_sound_striking_together_with_a_drum(name):
    """The drum explains the jump in energy, unless we already know something else struck too."""
    stems, mix, _ = with_effect(name, 9.0, split={"drums": 0.9, "other": 0.1})
    (e,) = find_effects(stems, mix, SR, KNOWN, foreign=[9.0])
    assert e.start == pytest.approx(9.0, abs=0.05)


def test_rough_separation_creates_no_sounds_of_its_own(tmp_path):
    """The fast separator spreads a kick up to 80 ms ahead of its attack."""
    from stemsight.plugins import AudioBuffer, PluginContext
    from stemsight.plugins.registry import discover

    separator = discover(entry_points=False, user_dir=None).get("separators", "dsp_hpss")()
    stems = {k: v.samples for k, v in separator.separate(AudioBuffer(SONG.audio, SR), PluginContext("cpu", tmp_path)).items()}
    beats = [round(b * 0.5, 4) for b in range(32)]
    assert [e for e in find_effects(stems, SONG.audio, SR, [t for t, _ in SONG.drums], notes=beats) if not e.tonal] == []


def test_the_end_is_judged_only_where_the_sound_is():
    """Bass that swells after a hiss, at the other end of the spectrum, does not make the hiss longer."""
    stems, _, _ = with_effect("burst", 9.3)
    t = np.arange(3 * SR) / SR
    swell = 0.12 * np.sin(2 * np.pi * 55 * t) * np.minimum(1, t / 1.5)
    for c in (0, 1):
        place(stems["other"][c], swell, 9.35)
    (e,) = [e for e in found(stems, sum(stems.values())) if not e.tonal]
    assert (e.start, e.end) == (pytest.approx(9.3, abs=0.05), pytest.approx(9.7, abs=0.12))


def test_a_faint_leak_of_the_music_is_not_an_effect():
    """A stem that should be silent often holds a gated, faint copy of the rest."""
    leak = np.zeros_like(SONG.audio)
    for a in (3.2, 5.05, 7.3):
        i, j = int(a * SR), int((a + 0.25) * SR)
        leak[:, i:j] = 0.12 * SONG.stems["other"][:, i:j]
    stems = {**{k: v.copy() for k, v in SONG.stems.items()}, "vocals": leak}
    stems["other"] = stems["other"] - leak
    assert found(stems, SONG.audio) == []


def test_a_note_does_not_explain_a_noise():
    """A rumble makes the transcriber hear sounding notes start again; those must not account for the rumble."""
    stems, mix, _ = with_effect("boom", 6.8)
    (e,) = find_effects(stems, mix, SR, KNOWN, notes=[6.81])
    assert e.start == pytest.approx(6.8, abs=0.05)
    drums = [t for t, _ in SONG.drums]
    beats = [round(b * 0.5, 4) for b in range(32)]
    assert find_effects(SONG.stems, SONG.audio, SR, drums, notes=beats) == []


def test_quieter_effect():
    stems, mix, _ = with_effect("burst", 9.3, gain=0.35)
    assert [round(e.start, 1) for e in found(stems, mix)] == [9.3]


def test_ordinary_music_has_no_effects():
    assert found(SONG.stems, SONG.audio) == []


def test_two_effects_are_two_events():
    stems, mix, _ = with_effect("burst", 3.2)
    place(stems["other"][0], effect("boom"), 10.8)
    place(stems["other"][1], effect("boom"), 10.8)
    assert [round(e.start, 1) for e in found(stems, sum(stems.values()))] == [3.2, 10.8]


def test_level_and_brightness_describe_the_effect_not_the_music():
    stems, mix, fx = with_effect("burst", 9.3)
    (e,) = found(stems, mix)
    true_level = 10 * np.log10(np.mean(fx[int(9.3 * SR) : int(9.7 * SR)] ** 2))
    assert e.level_dbfs == pytest.approx(true_level, abs=3)
    assert 2000 < e.centroid_hz < 5000


@pytest.mark.parametrize("split", [{"other": 1.0}, {"other": 0.5, "drums": 0.5}, {"residual": 1.0}])
def test_taking_an_effect_out_keeps_the_sum_and_isolates_it(split):
    stems, mix, fx = with_effect("burst", 9.3, split=split)
    before = sum(v.astype(np.float64) for v in stems.values())
    lane, rest = take_out(stems, found(stems, mix), SR)
    after = lane.astype(np.float64) + sum(v.astype(np.float64) for v in rest.values())
    assert np.max(np.abs(before - after)) < 1e-6
    a, b = int(9.25 * SR), int(9.75 * SR)
    error = np.sum((lane[0, a:b] - fx[a:b]) ** 2) / np.sum(fx[a:b] ** 2)
    assert error < 0.25  # at least 6 dB cleaner than leaving the music in
    assert not lane[:, : int(9.1 * SR)].any() and not lane[:, int(10.1 * SR) :].any()


def test_nothing_to_take_out():
    lane, rest = take_out(SONG.stems, [], SR)
    assert not lane.any() and all(rest[k] is SONG.stems[k] for k in rest)


@pytest.mark.parametrize("sec", [0.0, 0.01, 0.3])
def test_short_audio(sec):
    x = np.zeros((2, int(sec * SR)), np.float32)
    assert found({"other": x}, x, []) == []


def test_sound_in_an_otherwise_silent_recording():
    x = np.zeros((1, 5 * SR), np.float32)
    place(x[0], effect("boom"), 2.0)
    (e,) = found({"other": x}, x, [])
    assert e.start == pytest.approx(2.0, abs=0.05)


def test_chord_changes_the_transcriber_missed_are_not_effects():
    x = np.stack([0.5 * chord_progression(["Em", "G", "D", "A"], 120)[0]] * 2).astype(np.float32)
    assert [e for e in found({"other": x}, x, []) if not e.tonal] == []
