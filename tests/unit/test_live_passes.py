"""When Pass B listens to what, and what Pass A guesses in the meantime."""

import numpy as np
import pytest

from stemsight.dsp.grid import BeatGrid  # noqa: F401  (loads the package before the timings below)
from stemsight.engine.offline import Options
from stemsight.live.draft import Drafter
from stemsight.live.refine import FAR_SEC, HOP_SEC, WINDOW_SEC, Planner, Refiner
from stemsight.models import tagger
from stemsight.plugins import AudioBuffer, SeparatorPlugin
from stemsight.plugins.registry import Registry, discover
from stemsight.schema import ChordEvent, DrumEvent, SfxEvent
from tests.synth.audio import DRUMS, SR, noise_burst, place, song, stereo

RATE = 1000


def run(plan, heard_at, sec, total):
    """Play a recording of `total` seconds against a Pass B that needs `sec(k)` seconds for window k."""
    now, out, quiet = 0.0, [], np.zeros((1, round(WINDOW_SEC * RATE)), np.float32)
    while True:
        heard = min(total, heard_at(now))
        s = plan.next(round(heard * RATE), heard >= total)
        if s is None:
            if out and out[-1].last:
                return out, now
            now += 0.1
            continue
        s = plan.settle(s, quiet[:, : s.end - s.start])
        out.append(s)
        took = sec(len(out) - 1)
        plan.took(took)
        now += took


@pytest.mark.parametrize("total", [0.5, 11.9, 12.0, 12.1, 18.0, 40.3, 90.0])
@pytest.mark.parametrize("took", [1.0, 5.5, 20.0])
def test_every_sample_is_settled_once_whatever_the_speed(total, took):
    out, _ = run(Planner(RATE), lambda now: now, lambda k: took, total)
    edges = [out[0].settle[0], *(s.settle[1] for s in out)]
    assert edges[0] == 0 and edges[-1] == round(total * RATE) and edges == sorted(set(edges))
    assert all(a.settle[1] == b.settle[0] for a, b in zip(out, out[1:], strict=False))
    assert [s.last for s in out] == [False] * (len(out) - 1) + [True]
    for s in out:
        assert s.start <= s.settle[0] and s.settle[1] <= s.end and s.end - s.start <= WINDOW_SEC * RATE
        assert s.last or s.end - s.settle[1] >= RATE, "a cut needs context on its right"
        assert s.settle[0] == 0 or s.settle[0] - s.start >= RATE, "and on its left"


def test_a_quick_pass_b_steps_6_seconds_and_a_slow_one_9():
    quick, _ = run(Planner(RATE), lambda now: now, lambda k: 3.0, 80)
    slow, _ = run(Planner(RATE), lambda now: now, lambda k: 7.0, 80)
    step = lambda out: {b.start - a.start for a, b in zip(out[2:-1], out[3:-1], strict=False)}  # noqa: E731
    assert step(quick) == {round(HOP_SEC * RATE)}
    assert step(slow) == {round(1.25 * 7 * RATE), round(FAR_SEC * RATE)} or step(slow) == {round(1.25 * 7 * RATE)}


def test_after_a_slow_spell_it_catches_up_and_returns_to_small_steps():
    plan = Planner(RATE)
    out, _ = run(plan, lambda now: now, lambda k: 15.0 if k in (2, 3) else 3.0, 160)
    steps = [b.start - a.start for a, b in zip(out[:-1], out[1:-1], strict=False)]
    assert max(steps) == FAR_SEC * RATE and steps[-1] == HOP_SEC * RATE


def test_it_waits_for_a_full_window_while_recording_goes_on():
    plan = Planner(RATE)
    assert plan.next(round(11.9 * RATE), False) is None and plan.next(12 * RATE, False) is not None
    assert plan.next(0, True) is None


class TestRefiner:
    @pytest.fixture(scope="class")
    def s(self):
        return song(120)

    @pytest.fixture(scope="class")
    def refiner(self):
        r = Refiner(Options(quality="fast", speech=False), discover(entry_points=False, user_dir=None))
        yield r
        r.close()

    def test_one_window_is_heard_like_a_file(self, s, refiner):
        x = s.audio[:, : 12 * SR].astype(np.float32)
        w = refiner(x, SR, 5 * SR, (5 * SR, 13 * SR), False)
        assert w.start == 5 * SR and w.settle == (5 * SR, 13 * SR) and np.array_equal(w.mix, x)
        assert set(w.lanes) <= set(w.events) | set(w.lanes) and len(w.events["drums"]) > 10
        assert w.audit.null_test.passed and len(w.beats) >= 20 and len(w.chroma)

    def test_the_models_are_loaded_once(self, s, refiner):
        x = s.audio[:, : 12 * SR].astype(np.float32)
        namer = refiner.namer
        refiner(x, SR, 0, (0, 6 * SR), False)
        assert refiner.namer is namer and refiner.pool.keep

    def test_when_everything_fails_the_sound_is_still_accounted_for(self, s, monkeypatch):
        class Boom(SeparatorPlugin):
            id, version, license, stem_roles = "boom", "1", "MIT", {"drums": "drums"}

            def separate(self, mix: AudioBuffer, ctx):
                raise RuntimeError("boom")

        r = Refiner(Options(quality="fast", speech=False), Registry({}, []))
        monkeypatch.setattr("stemsight.live.refine.Analyzer.explore", lambda self: 1 / 0)
        x = s.audio[:, : 4 * SR].astype(np.float32)
        w = r(x, SR, 0, (0, 4 * SR), True)
        assert w.lanes == {} and w.audit.null_test.passed and w.audit.residual_pct == pytest.approx(100)
        assert [d.code for d in w.diagnostics] == ["WINDOW_FAILED"] and "ZeroDivisionError" in w.diagnostics[0].message
        assert w.events["residual"] and w.audit.significant_residual_regions
        r.close()


class TestDrafts:
    def drafts(self, x, sec, every=0.5):
        d, out, bpm = Drafter(SR, discover(entry_points=False, user_dir=None)), {}, None
        read = lambda a, b: x[:, max(0, a) : b]  # noqa: E731
        for t in np.arange(every, sec + 0.01, every):
            events, guess = d.step(read, round(t * SR))
            for track, e in events:
                assert e.status == "draft" and e.source_pass == "A" and e.end_sample <= round(t * SR) + SR // 2
                out[e.id] = (track, e)
            bpm = guess or bpm
        return list(out.values()), bpm

    def test_a_song_gives_drums_chords_and_a_tempo(self):
        s = song(120)
        n = round(12 * SR)
        got, bpm = self.drafts(s.audio[:, :n].astype(np.float32), 12)
        hits = [e for _, e in got if isinstance(e, DrumEvent)]
        truth = np.array([t for t, _ in s.drums if 1 < t < 11.5])
        times = np.array([e.start_sec for e in hits])
        assert np.mean([np.min(np.abs(times - t)) < 0.05 for t in truth]) > 0.8
        assert bpm and bpm[0] == pytest.approx(120, rel=0.03)
        assert any(isinstance(e, ChordEvent) for _, e in got)

    def test_no_hit_is_drafted_twice(self):
        x = np.zeros(10 * SR)
        s = song(120)
        x = s.audio[:, : 10 * SR].astype(np.float32)
        hits = sorted((e.drum, e.start_sec) for _, e in self.drafts(x, 10)[0] if isinstance(e, DrumEvent))
        assert all(a[0] != b[0] or b[1] - a[1] > 0.05 for a, b in zip(hits, hits[1:], strict=False))

    @pytest.mark.parametrize("sound", ["silence", "noise", "hiss"])
    def test_nothing_is_made_up_from_silence_or_noise(self, sound):
        g = np.random.default_rng(0)
        level = {"silence": 0.0, "noise": 0.05, "hiss": 0.001}[sound]
        x = (level * g.standard_normal((2, 6 * SR))).astype(np.float32)
        got, bpm = self.drafts(x, 6)
        assert bpm is None and not [e for _, e in got if not isinstance(e, SfxEvent)]

    def test_a_thump_without_music_is_no_drum(self):
        x = np.zeros(6 * SR)
        place(x, 0.8 * DRUMS["kick"](), 3.0)
        place(x, noise_burst(0.3, 0.2), 4.0)
        assert not [e for _, e in self.drafts(stereo(x).astype(np.float32), 6)[0] if isinstance(e, DrumEvent)]

    def test_a_sound_that_goes_on_stays_one_event(self, monkeypatch):
        rain = tagger.LABELS.index("Rain")
        scores = np.zeros((1, len(tagger.LABELS)))
        scores[0, rain] = 0.6
        monkeypatch.setattr("stemsight.live.draft.tagger.scores", lambda *a, **k: (np.zeros(1), scores))
        x = (0.05 * np.random.default_rng(0).standard_normal((1, 6 * SR))).astype(np.float32)
        ((_, e),) = self.drafts(x, 6)[0]
        assert isinstance(e, SfxEvent) and e.tags[0].label == "Rain" and e.end_sec == pytest.approx(6) and e.start_sec < 0.1
