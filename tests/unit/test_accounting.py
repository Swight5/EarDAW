"""Every leftover gets an event of its own, unless it is only a faint copy of something already known."""

import numpy as np
import pytest

from stemsight.dsp.drums import DrumHit
from stemsight.dsp.notes import Note
from stemsight.engine.accounting import balance
from stemsight.engine.events import Clock, drum_event, note_event, unclassified_event
from stemsight.engine.naming import Namer
from stemsight.plugins import PluginContext
from stemsight.plugins.registry import Registry
from tests.synth.audio import DRUMS, SR, noise_burst, place, stereo, tone

SEC = 6
KICKS, NOTES = [0.5, 1.5, 2.5, 3.5, 4.5], [1.0, 2.0, 3.0, 4.0]
CLOCK = Clock(SR, SEC * SR, None)


@pytest.fixture
def namer(tmp_path):
    return Namer(Registry({}, []), PluginContext("cpu", tmp_path))


def lanes():
    drums, bass = np.zeros(SEC * SR), np.zeros(SEC * SR)
    for t in KICKS:
        place(drums, 0.8 * DRUMS["kick"](), t)
    for t in NOTES:
        place(bass, tone(40, 0.45, 0.4), t)
    events = {
        "drums": [drum_event(CLOCK, "drums", DrumHit(t, t + 0.1, "kick", 100, 0.9)) for t in KICKS],
        "bass": [note_event(CLOCK, "bass", Note(t, t + 0.45, 40, 90, 0.9)) for t in NOTES],
        "residual": [],
    }
    return {"drums": stereo(drums), "bass": stereo(bass)}, events


def test_a_leak_in_the_residual_points_to_the_sound_it_came_from(namer):
    stems, events = lanes()
    mix = sum(stems.values()) + 0.04 * stems["drums"]
    ids = {e.id for e in events["drums"]}
    residual, audit = balance(mix, stems, events, CLOCK, namer)
    assert len(audit.significant_residual_regions) >= len(KICKS)
    assert {r.event_id for r in audit.significant_residual_regions} <= ids
    assert events["residual"] == [] and audit.null_test.passed


def test_an_unknown_sound_in_the_residual_gets_its_own_event(namer):
    stems, events = lanes()
    extra = np.zeros(SEC * SR)
    place(extra, noise_burst(0.3, 0.05), 2.6)
    mix = sum(stems.values()) + 0.04 * stems["drums"] + stereo(extra)
    _, audit = balance(mix, stems, events, CLOCK, namer)
    (e,) = events["residual"]
    assert e.type == "unclassified" and e.reason == "significant_residual"
    assert e.start_sec == pytest.approx(2.6, abs=0.05) and e.end_sec == pytest.approx(2.9, abs=0.05)
    assert e.id in {r.event_id for r in audit.significant_residual_regions}


def test_a_note_leaking_into_the_drums_is_not_a_drum_event(namer):
    stems, events = lanes()
    stems["drums"] = stems["drums"] + 0.08 * stems["bass"]
    before = len(events["drums"])
    _, audit = balance(sum(stems.values()), stems, events, CLOCK, namer)
    assert len(events["drums"]) == before
    share = {t.track: t.bleed_pct for t in audit.per_track}
    assert share["drums"] > 0.1 and share["bass"] == pytest.approx(0, abs=0.01)


def test_an_unknown_sound_in_a_stem_gets_an_event_there(namer):
    stems, events = lanes()
    extra = np.zeros(SEC * SR)
    place(extra, noise_burst(0.3, 0.1), 5.2)
    stems["bass"] = stems["bass"] + stereo(extra)
    _, audit = balance(sum(stems.values()), stems, events, CLOCK, namer)
    (e,) = [e for e in events["bass"] if e.type == "unclassified"]
    assert e.reason == "uncovered_stem_energy" and e.start_sec == pytest.approx(5.2, abs=0.05)
    assert next(t for t in audit.per_track if t.track == "bass").event_coverage_pct < 100


def test_the_tail_of_a_drum_needs_no_event(namer):
    stems, events = lanes()
    for e in events["drums"]:  # the kick rings for longer than the event says
        e.end_sample = e.start_sample + int(0.03 * SR)
        e.end_sec = e.end_sample / SR
    _, audit = balance(sum(stems.values()), stems, events, CLOCK, namer)
    assert {e.type for e in events["drums"]} == {"drum_hit"}
    assert next(t for t in audit.per_track if t.track == "drums").event_coverage_pct > 98


def test_a_sound_already_reported_as_unknown_is_not_reported_twice(namer):
    stems, events = lanes()
    fx = np.zeros(SEC * SR)
    place(fx, noise_burst(0.3, 0.1), 5.2)
    stems["sfx_foley"] = stereo(fx)
    events["sfx_foley"] = [unclassified_event(CLOCK, "sfx_foley", 5.2, 5.5, "low_confidence", -25, 3000, [])]
    _, audit = balance(sum(stems.values()), stems, events, CLOCK, namer)
    assert len(events["sfx_foley"]) == 1
    assert next(t for t in audit.per_track if t.track == "sfx_foley").event_coverage_pct == pytest.approx(0, abs=1)


def test_what_is_left_of_a_reported_sound_in_another_stem_points_to_it(namer):
    """Lifting a sound out of a stem never gets all of it."""
    stems, events = lanes()
    fx = np.zeros(SEC * SR)
    place(fx, noise_burst(0.3, 0.1), 5.2)
    stems["sfx_foley"] = stereo(fx)
    stems["drums"] = stems["drums"] + 0.3 * stereo(fx)
    events["sfx_foley"] = [unclassified_event(CLOCK, "sfx_foley", 5.2, 5.5, "low_confidence", -25, 3000, [])]
    balance(sum(stems.values()), stems, events, CLOCK, namer)
    assert {e.type for e in events["drums"]} == {"drum_hit"}


def test_the_books_of_two_halves_add_up_to_those_of_the_whole(namer):
    """Live windows overlap, and each accounts only for the part that it settles."""
    from copy import deepcopy

    stems, events = lanes()
    extra = np.zeros(SEC * SR)
    place(extra, noise_burst(0.3, 0.05), 1.2)
    place(extra, noise_burst(0.3, 0.05), 4.2)
    stems["drums"] = stems["drums"] + stereo(extra)
    mix = np.sum(list(stems.values()), axis=0)
    cut = 3 * SR

    def explained(within=None):
        a, b = within or (0, SEC * SR)
        _, audit = balance(mix, stems, deepcopy(events), CLOCK, namer, within=within)
        return {t.track: t.event_coverage_pct / 100 * float(np.sum(stems[t.track][:, a:b].astype(float) ** 2)) for t in audit.per_track}

    whole, left, right = explained(), explained((0, cut)), explained((cut, SEC * SR))
    for name, value in whole.items():
        assert left[name] + right[name] == pytest.approx(value, rel=1e-6)
    assert left["drums"] != pytest.approx(whole["drums"], rel=0.1)
