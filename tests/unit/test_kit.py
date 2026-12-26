"""Telling foreign sounds in a drum stem apart from the kit itself."""

import numpy as np
import pytest

from stemsight.dsp.drums import classify_drums
from stemsight.dsp.kit import find_foreign
from tests.synth.audio import SR, drum_pattern, effect, place, random_kit

BPM = 120
FIRST = 0.1  # where drum_pattern puts its first beat
BEAT_8 = FIRST + 8 * 60 / BPM


def off_grid(t):
    """Seconds to the nearest quarter or third of a beat, as the beat grid reports it."""
    beat = 60 / BPM
    return min(abs(((t - FIRST) / beat) % 1 - g) for g in (0, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1)) * beat


def drums(seed, *extras):
    """Four bars of a random kit with (sound, time) pairs added."""
    x, _ = drum_pattern(random_kit(seed), BPM, 4, seed=seed)
    for sound, at in extras:
        place(x, sound, at)
    return x


def foreign(x, grid=off_grid):
    """Times of foreign sounds, and of the drum hits that were really something else."""
    hits = classify_drums(x, SR)
    found = find_foreign(x, SR, hits, grid)
    return found.times, [hits[i].time for i in found.hits]


@pytest.mark.parametrize("seed", [0, 3, 7])
@pytest.mark.parametrize("name", ["burst", "crackle"])
def test_a_sound_unlike_the_kit_and_off_the_beat(name, seed):
    """A low rumble is left out: at full strength in the drum stem it cannot be told from a tom."""
    at = BEAT_8 + (0 if name == "crackle" else 0.06)
    times, hits = foreign(drums(seed, (effect(name), at)))
    assert times and all(at - 0.05 < t < at + 0.55 for t in [*times, *hits])


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_a_sound_on_the_beat_that_does_not_fade(seed):
    """It lands on a kick here, which must not hide it."""
    times, hits = foreign(drums(seed, (effect("burst"), BEAT_8)))
    assert times[0] == pytest.approx(BEAT_8, abs=0.02) and all(-0.05 < t - BEAT_8 < 0.45 for t in [*times, *hits])


@pytest.mark.parametrize("seed", range(6))
def test_the_kit_alone_has_no_foreign_hits(seed):
    assert foreign(drums(seed)) == ([], [])


@pytest.mark.parametrize("seed", range(6))
def test_a_crash_and_a_fill_heard_once_belong_to_the_kit(seed):
    kit = random_kit(seed)
    x = drums(seed, (0.8 * kit["cymbal"], BEAT_8), *((0.7 * kit["tom"], BEAT_8 + 2 + i * 0.125) for i in range(4)))
    assert foreign(x) == ([], [])


def test_a_low_rumble_after_rough_separation():
    """Fast mode leaves only part of a rumble in the drum stem, where it could pass for a tom."""
    from pathlib import Path

    from stemsight.plugins import AudioBuffer, PluginContext
    from stemsight.plugins.registry import discover
    from tests.synth.audio import song

    s = song(BPM, sfx_at=None)
    extra = np.zeros(s.audio.shape[1])
    place(extra, 0.6 * effect("boom"), 6.8)
    mix = s.audio + extra.astype(np.float32)
    separator = discover(entry_points=False, user_dir=None).get("separators", "dsp_hpss")()
    stem = separator.separate(AudioBuffer(mix, SR), PluginContext("cpu", Path()))["drums"].samples.mean(0)
    hits = classify_drums(stem, SR, mix.mean(0))
    found = find_foreign(stem, SR, hits, lambda t: off_grid(t + FIRST), mix.mean(0))
    assert found.times and all(6.75 < t < 7.4 for t in found.times)


def test_a_kick_during_a_foreign_sound_is_still_a_kick():
    x = drums(3, (effect("laser"), BEAT_8 - 0.2), (random_kit(3)["kick"], BEAT_8))
    hits = classify_drums(x, SR)
    gone = find_foreign(x, SR, hits, off_grid).hits
    assert any(h.drum == "kick" and abs(h.time - BEAT_8) < 0.02 for i, h in enumerate(hits) if i not in gone)


def test_without_a_beat_grid_only_the_sound_itself_counts():
    times, hits = foreign(drums(3, (effect("burst"), BEAT_8)), grid=None)
    assert times and all(-0.05 < t - BEAT_8 < 0.45 for t in [*times, *hits])


def test_too_few_hits_to_know_the_kit():
    x = np.zeros(3 * SR)
    place(x, effect("burst"), 1.0)
    assert foreign(x) == ([], [])
    assert not find_foreign(np.zeros(SR), SR, [], off_grid).times
