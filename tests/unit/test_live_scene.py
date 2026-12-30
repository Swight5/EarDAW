"""A project that is still being recorded: every revision adds up, nothing vanishes without a line in the log."""

import json

import numpy as np
import pytest

from eardaw.audit.residual import compute_residual, energy_shares, null_test
from eardaw.live.capture import Spool
from eardaw.live.scene import EDGE_SEC, HOP_SEC, LiveScene, Window
from eardaw.project import ProjectReader
from eardaw.project.revisions import replay
from eardaw.schema import (
    CaptureSource,
    DrumEvent,
    NullTestResult,
    ResidualAudit,
    ResidualRegion,
    TrackAudit,
    UnclassifiedEvent,
    event_id,
)
from tests.unit.test_reconcile import DRAFT, chord, hit, note, say

SR = 8000
SEC = 24


@pytest.fixture(autouse=True)
def slow_rate(monkeypatch):
    monkeypatch.setattr("tests.unit.test_reconcile.SR", SR)


def noise(seed, sec=SEC):
    return (0.1 * np.random.default_rng(seed).standard_normal((2, sec * SR))).astype(np.float32)


@pytest.fixture
def live(tmp_path):
    root = tmp_path / "x.eardaw"
    spool = Spool(root / "original.wav", SR, 2)
    scene = LiveScene(root, spool, CaptureSource(kind="microphone", name="test"), "test-live", "fast")
    yield scene
    scene.close()


MIX, STEM = noise(1), {"drums": 0.5 * noise(2), "bass": 0.7 * noise(3)}


def window(a, b, settle, events=None, lanes=("drums", "bass"), last=False, **more):
    """What Pass B found between seconds a and b. Its events are given in seconds of the recording."""
    lo, hi = a * SR, b * SR
    mix = MIX[:, lo:hi]
    stems = {k: STEM[k][:, lo:hi] for k in lanes}
    residual = compute_residual(mix, stems)
    s, e = (round(t * SR) - lo for t in settle)
    shares = energy_shares(mix[:, s:e], {k: v[:, s:e] for k, v in stems.items()}, residual[:, s:e])
    test = null_test(mix, stems, residual)
    audit = ResidualAudit(
        mix_energy=shares.mix_energy, named_tracks_pct=100 - shares.residual_pct, residual_pct=shares.residual_pct, residual_to_mix_db=shares.residual_to_mix_db,
        per_track=[TrackAudit(track=k, energy=shares.per_stem_energy[k], projection_pct=shares.per_stem_pct[k], event_coverage_pct=50, bleed_pct=10) for k in stems],
        null_test=NullTestResult(peak_error=test.peak_error, tolerance=test.tolerance, passed=test.passed), event_coverage_pct=50,
        significant_residual_regions=more.pop("regions", []),
    )  # fmt: skip

    def back(e):
        shift = {"start_sample": e.start_sample - lo, "end_sample": e.end_sample - lo, "start_sec": e.start_sec - a, "end_sec": e.end_sec - a}
        words = [w.model_copy(update={"start_sample": w.start_sample - lo, "end_sample": w.end_sample - lo, "start_sec": w.start_sec - a, "end_sec": w.end_sec - a}) for w in getattr(e, "words", [])]
        return e.model_copy(update={**shift, **({"words": words} if words else {})})

    return Window(
        start=lo, mix=mix, lanes={k: (k, "dsp", v) for k, v in stems.items()}, events={t: [back(e) for e in es] for t, es in (events or {}).items()},
        audit=audit, settle=(lo + s, lo + e), last=last, **more,
    )  # fmt: skip


def record(live, sec):
    live.original.append(MIX[:, live.original.frames : sec * SR])
    live.original.flush()


def on_disk(live):
    """Read the project as another program would, and recheck the sum from the files."""
    live.save()
    reader = ProjectReader(live.root)
    problems, test = reader.check()
    assert problems == [] and test.passed and test.tolerance == 2.0**-22
    logged = replay(reader.revisions())
    shown = {e.id: e.model_dump(mode="json", exclude={"position"}) for t in reader.scene.tracks for e in t.events}
    assert {k: {x: y for x, y in v.items() if x not in ("track", "position")} for k, v in logged.items()} == shown
    return reader


def test_before_anything_is_separated_everything_is_residual(live):
    record(live, 5)
    live.draft([("drums", hit(1.0, **DRAFT))])
    reader = on_disk(live)
    scene = reader.scene
    assert (scene.meta.refinement_status, scene.meta.locked_until_sample, scene.meta.duration_samples) == ("draft", 0, 5 * SR)
    assert scene.residual_audit.residual_pct == pytest.approx(100) and scene.residual_audit.null_test.passed
    assert np.array_equal(reader.audio("residual").samples, MIX[:, : 5 * SR])
    assert [e.status for e in scene.track("drums").events] == ["draft"] and scene.track("drums").stem_audio_path is None


def test_every_revision_adds_up_while_windows_and_drafts_alternate(live):
    seen = []
    for end, w in [
        (13, window(0, 12, (0, 9), {"drums": [hit(1.0), hit(10.0)], "bass": [note(2, 3, 40)]})),
        (19, window(6, 18, (9, 15), {"drums": [hit(10.0), hit(16)]})),
        (24, window(12, 24, (15, 24), {"drums": [hit(16), hit(23.9)]}, last=True)),
    ]:
        record(live, end)
        live.draft([("drums", hit(end - 0.5, **DRAFT))])
        seen.append(on_disk(live).scene.meta.revision_id)
        live.refine(w)
        reader = on_disk(live)
        seen.append(reader.scene.meta.revision_id)
        cut = w.settle[1]
        for name in ("drums", "bass"):
            x = reader.audio(name).samples
            assert x.shape == (2, end * SR) and not x[:, cut:].any()
            np.testing.assert_allclose(x[:, :cut], STEM[name][:, :cut], atol=1e-7)
        assert np.array_equal(reader.audio("residual").samples[:, cut:], MIX[:, cut : end * SR])
        audit = reader.scene.residual_audit
        assert audit.residual_pct + sum(t.projection_pct for t in audit.per_track) == pytest.approx(100, abs=1e-6)
    assert seen == list(range(1, 7))
    assert all(e.status == "locked" for t in reader.scene.tracks for e in t.events)
    whole = energy_shares(MIX, STEM, compute_residual(MIX, STEM))
    got = {t.track: t for t in audit.per_track}
    assert got["bass"].projection_pct == pytest.approx(whole.per_stem_pct["bass"], abs=1e-3)
    assert (got["bass"].event_coverage_pct, got["bass"].bleed_pct) == (pytest.approx(50), pytest.approx(10))


def test_a_draft_goes_refined_then_locked_and_the_log_tells_the_whole_story(live):
    record(live, 13)
    live.draft([("drums", d := hit(10.0, **DRAFT))])
    live.refine(window(0, 12, (0, 9), {"drums": [hit(10.01, "snare")]}))
    (e,) = on_disk(live).scene.track("drums").events
    assert (e.drum, e.status, e.source_pass, e.supersedes) == ("snare", "refined", "B", [d.id])
    record(live, 24)
    live.refine(window(6, 18, (9, 15), {"drums": [hit(10.0, "snare")]}))
    (e2,) = on_disk(live).scene.track("drums").events
    assert (e2.id, e2.status, e2.start_sec) == (e.id, "locked", 10.0)
    ops = [(c["op"], c["target_id"], c["reason"]) for r in ProjectReader(live.root).revisions() for c in r["changes"] if c["target_id"] in (d.id, e.id)]
    assert ops == [("add", d.id, "heard_live"), ("supersede", d.id, "replaced_by_pass_b"), ("add", e.id, "refined"), ("update", e.id, "heard_again_with_more_context")]
    gone = next(c for r in ProjectReader(live.root).revisions() for c in r["changes"] if c["op"] == "supersede")
    assert gone["before"]["drum"] == "kick" and gone["after"] == {"superseded_by": [e.id]}


def test_no_operation_can_delete(live):
    record(live, 13)
    live.draft([("drums", hit(3.0, **DRAFT)), ("chords_harmony", chord(4, 6, **DRAFT))])
    live.refine(window(0, 12, (0, 9)))
    lines = [json.loads(x) for x in (live.root / "revisions.jsonl").read_text("utf-8").splitlines()]
    assert {c["op"] for r in lines for c in r["changes"]} <= {"add", "update", "supersede", "lock"}
    assert [r["from_revision"] for r in lines] == [r["to_revision"] - 1 for r in lines] == list(range(len(lines)))
    with pytest.raises(AssertionError, match="without a reason"):
        live._publish({}, {})  # whatever goes has to say why


def test_a_locked_stretch_never_changes_again(live):
    record(live, 24)
    live.refine(window(0, 12, (0, 9), {"drums": [hit(1.0), hit(5.0)]}))
    locked = {e.id: e for e in on_disk(live).scene.track("drums").events}
    stem = (live.root / "stems" / "drums.wav").read_bytes()[58:]
    live.refine(window(6, 18, (9, 15), {"drums": [hit(7.0, "snare"), hit(16)]}))
    after = {e.id: e for e in on_disk(live).scene.track("drums").events}
    assert all(after[k].model_dump(exclude={"position"}) == e.model_dump(exclude={"position"}) for k, e in locked.items())
    assert (live.root / "stems" / "drums.wav").read_bytes()[58:].startswith(stem)


def test_a_lane_that_appears_late_starts_with_silence_and_one_that_ends_goes_silent(live):
    record(live, 24)
    live.refine(window(0, 12, (0, 9), lanes=("bass",)))
    live.refine(window(6, 18, (9, 15), lanes=("drums",)))
    live.refine(window(12, 24, (15, 24), lanes=("bass",), last=True))
    reader = on_disk(live)
    drums, bass = reader.audio("drums").samples, reader.audio("bass").samples
    assert not drums[:, : 9 * SR].any() and drums[:, 10 * SR : 14 * SR].any() and not drums[:, 16 * SR :].any()
    assert bass[:, : 9 * SR].any() and not bass[:, 10 * SR : 14 * SR].any() and bass[:, 16 * SR :].any()


def test_the_seam_between_two_windows_does_not_click(live, monkeypatch):
    record(live, 24)
    flat = {k: np.full((2, SEC * SR), v, np.float32) for k, v in (("drums", 0.2), ("bass", 0.0))}
    monkeypatch.setitem(STEM, "drums", flat["drums"])
    live.refine(window(0, 12, (0, 9)))
    monkeypatch.setitem(STEM, "drums", -flat["drums"])
    live.refine(window(6, 18, (9, 15)))
    x = on_disk(live).audio("drums").samples[0, : 15 * SR]
    assert np.max(np.abs(np.diff(x))) < 0.01  # a hard cut would jump by 0.4


def test_drafts_near_the_end_of_a_window_wait_for_the_next_one(live):
    record(live, 13)
    late = hit(12 - EDGE_SEC / 2, **DRAFT)
    live.draft([("drums", late)])
    live.refine(window(0, 12, (0, 9), {"drums": [hit(12 - EDGE_SEC / 2 + 0.01, "snare")]}))
    assert [e.id for e in on_disk(live).scene.track("drums").events] == [late.id]


def test_a_draft_that_comes_too_late_changes_nothing(live):
    record(live, 13)
    live.refine(window(0, 12, (0, 9), {"drums": [hit(1.0)]}))
    before = live.revision
    live.draft([("drums", hit(2.0, **DRAFT))])
    assert live.revision == before


def test_live_words_grow_and_only_the_part_that_pass_b_heard_is_replaced(live):
    record(live, 13)
    first = say("please listen", [10.8, 11.1], **DRAFT)
    live.draft([("vocals", first)])
    longer = say("please listen carefully now", [10.8, 11.1, 11.7, 12.3], **DRAFT).model_copy(update={"id": first.id})
    live.draft([("vocals", longer)])
    live.refine(window(0, 12, (0, 9), {"vocals": [say("Please listen,", [10.8, 11.1])]}, transcribed=True))
    said = {e.status: e.text for e in on_disk(live).scene.track("vocals").events}
    assert said == {"refined": "Please listen,", "draft": "carefully now"}
    live.draft([("vocals", say("please listen carefully now friends", [10.8, 11.1, 11.7, 12.3, 12.7], **DRAFT).model_copy(update={"id": first.id}))])
    said = {e.status: e.text for e in on_disk(live).scene.track("vocals").events}
    assert said == {"refined": "Please listen,", "draft": "carefully now friends"}


@pytest.mark.parametrize(("settled", "status"), [(11, "locked"), (9, "refined")])
def test_a_draft_that_goes_on_after_pass_b_kept_it_leaves_the_kept_part_alone(live, monkeypatch, settled, status):
    monkeypatch.setattr("eardaw.live.scene.pick_peaks", lambda y: np.array([round(10.0 / HOP_SEC)]))  # something does begin where the chord was heard
    record(live, 14)
    live.draft([("chords_harmony", d := chord(10.0, 10.9, "G", **DRAFT))])
    live.refine(window(0, 12, (0, settled)))
    (kept,) = on_disk(live).scene.track("chords_harmony").events
    assert (kept.id, kept.status, kept.source_pass) == (d.id, status, "A")
    for end in (13.0, 13.8):
        live.draft([("chords_harmony", chord(10.0, end, "G", **DRAFT).model_copy(update={"id": d.id}))])
        first, rest = on_disk(live).scene.track("chords_harmony").events
        assert first == kept
        assert (rest.status, rest.start_sample, rest.end_sec) == ("draft", live.judged, end) and rest.id != d.id


def test_a_residual_region_always_points_to_an_event_that_exists(live):
    record(live, 24)

    def left(start, end):
        a, b = round(start * SR), round(end * SR)
        return UnclassifiedEvent(id=event_id(start), start_sample=a, end_sample=b, start_sec=a / SR, end_sec=b / SR, confidence=0, source="residual_audit", reason="significant_residual", level_dbfs=-30, spectral_centroid_hz=900)

    e1, e2 = left(8, 10), left(8, 10)
    region = lambda e, a: [ResidualRegion(start_sample=e.start_sample - a * SR, end_sample=e.end_sample - a * SR, level_dbfs=-30, event_id=e.id)]  # noqa: E731
    live.refine(window(0, 12, (0, 9), {"residual": [e1]}, regions=region(e1, 0)))
    live.refine(window(6, 18, (9, 15), {"residual": [e2, left(12, 13)]}, regions=[*region(e2, 6), ResidualRegion(start_sample=6 * SR, end_sample=7 * SR, level_dbfs=-30, event_id="ev_000000000000")]))
    scene = on_disk(live).scene
    ids = {e.id for t in scene.tracks for e in t.events}
    regions = scene.residual_audit.significant_residual_regions
    assert [r.start_sample / SR for r in regions] == [8, 12] and {r.event_id for r in regions} <= ids


def test_the_beats_of_all_windows_make_one_grid(live):
    record(live, 24)
    beats = np.arange(0.1, 24, 0.5)
    for a, b, settle, last in ((0, 12, (0, 9), False), (6, 18, (9, 15), False), (12, 24, (15, 24), True)):
        inside = beats[(beats >= a) & (beats < b)] - a + 0.004 * (a // 6 % 2)
        live.refine(window(a, b, settle, {"drums": [hit(settle[0] + 1.1)]}, last=last, beats=inside, downbeats=inside[[i for i, t in enumerate(inside + a) if round((t - 0.1) / 0.5) % 4 == 0]], beat_confidence=0.9))
        scene = on_disk(live).scene
        assert scene.meta.bpm == pytest.approx(120, abs=0.5)
        got = np.array([x.sample for x in scene.beat_grid]) / SR
        heard = beats[beats < b]
        assert len(got) == len(heard) and np.max(np.abs(got - heard)) < 0.02
        assert [x.beat for x in scene.beat_grid][:5] == [1, 2, 3, 4, 1]
    assert all(e.position for e in scene.track("drums").events)


def test_two_events_never_share_an_id(live):
    record(live, 24)
    live.refine(window(0, 12, (0, 9), {"drums": [hit(1.0), hit(1.0), hit(1.0, "snare")]}))
    events = on_disk(live).scene.track("drums").events
    assert len({e.id for e in events}) == 3 and all(isinstance(e, DrumEvent) for e in events)


def test_a_window_may_not_leave_a_hole(live):
    record(live, 12)
    with pytest.raises(AssertionError, match="hole"):
        live.refine(window(2, 12, (0, 11)))


def test_a_long_scene_is_written_in_small_pieces(live, monkeypatch):
    """Turning everything into text in one go would hold up all other threads, and the microphone's callback is one of them."""
    from eardaw.live import scene as module

    record(live, 12)
    live.draft([("drums", hit(0.01 * k, **DRAFT)) for k in range(900)])
    sizes = []
    real = module._events_json
    monkeypatch.setattr(module, "_events_json", lambda events: sizes.append(len(events)) or real(events))
    live.save()
    assert sum(sizes) == 900 and max(sizes) <= 200
    assert ProjectReader(live.root).scene == live.scene()
