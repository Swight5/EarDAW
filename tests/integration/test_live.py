"""Live listening end to end: synthetic audio, chunk by chunk, through the real ring buffer, disk spool and both passes.

No test here opens a microphone.
"""

import gc
import json
import time

import numpy as np
import pytest

from stemsight.project import ProjectReader
from stemsight.project.bundle import read_float_wav
from stemsight.project.revisions import replay
from tests.synth.audio import SR, song
from tests.synth.live import needs_speech_models, record
from tests.synth.speech import speech_at


@pytest.fixture(scope="module")
def tune():
    return song(120, repeats=4, sfx_at=9.3)  # 32 s


def events(project, type=None):
    return [e for t in project.scene.tracks for e in t.events if type in (None, e.type)]


def log(root):
    return [json.loads(line) for line in (root / "log.jsonl").read_text("utf-8").splitlines()]


def check(root, audio, sr=SR):
    """What has to hold for every finished recording."""
    project = ProjectReader(root)
    scene, meta = project.scene, project.scene.meta
    problems, test = project.check()
    assert problems == [] and test.passed and test.peak_error <= 2.0**-22 * max(1, np.abs(audio).max())
    x, rate = read_float_wav(root / "original.wav")
    assert rate == sr and np.array_equal(x, audio)
    assert meta.refinement_status == "locked" and meta.locked_until_sample == meta.duration_samples == audio.shape[1]
    assert all(e.status == "locked" for e in events(project))
    lines = project.revisions()
    assert [r["to_revision"] for r in lines] == list(range(1, meta.revision_id + 1))
    alive = replay(lines)
    assert set(alive) == {e.id for e in events(project)}
    ids = [e.id for e in events(project)]
    assert len(ids) == len(set(ids))
    assert {r.event_id for r in scene.residual_audit.significant_residual_regions} <= set(ids)
    return project


@pytest.fixture(scope="module")
def session(tune, tmp_path_factory):
    root = tmp_path_factory.mktemp("live") / "song.stemsight"
    seen = []

    def watch(s, told):
        real = s.scene_saved

        def saved():
            real()
            project = ProjectReader(root)
            problems, test = project.check()
            seen.append((s.scene.locked, problems, test.passed, project.scene.meta.refinement_status))

        s.scene_saved = saved
        s.looked_at = []
        tidy = s.tidy

        def tidied():
            tidy()
            s.looked_at.append(len(gc.get_objects()))

        s.tidy = tidied

    s, told = record(root, tune.audio, speed=2.0, before=watch)
    return s, told, root, seen


class TestSession:
    def test_the_finished_recording_adds_up(self, session, tune):
        project = check(session[2], tune.audio)
        assert project.critique and project.critique.revision_id == project.scene.meta.revision_id
        meta = project.scene.meta
        assert meta.integrated_lufs and meta.original_sha256 and meta.bpm == pytest.approx(120, abs=1)
        assert project.scene.timeline_sections and all(t.fx_profile for t in project.scene.tracks if t.stem_audio_path)
        assert (project.root / "midi" / "drums.mid").exists()

    def test_the_parts_add_up_at_every_look_while_it_was_recording(self, session):
        seen = session[3]
        assert len(seen) >= 4 and all(problems == [] and passed for _, problems, passed, _ in seen)
        assert {"draft", "refining"} <= {status for *_, status in seen}

    def test_python_never_stops_all_threads_to_search_the_whole_project_for_garbage(self, session):
        looked_at = session[0].looked_at
        assert len(looked_at) >= 3 and all(n < 20_000 for n in looked_at), "what earlier windows left must be set aside"
        assert gc.get_freeze_count() == 0, "afterwards the program is as it was"

    def test_drafts_come_first_and_pass_b_supersedes_them(self, session):
        lines = ProjectReader(session[2]).revisions()
        changes = [c for r in lines for c in r["changes"] if c["path"].endswith("/events")]
        drafts = {c["target_id"] for c in changes if c["op"] == "add" and c["after"]["status"] == "draft"}
        gone = [c for c in changes if c["op"] == "supersede" and c["target_id"] in drafts]
        replaced = [c for c in gone if c["reason"] == "replaced_by_pass_b"]
        assert len(drafts) > 40 and len(replaced) > 0.6 * len(drafts)
        assert all(c["after"]["superseded_by"] for c in replaced) and all(c["reason"] for c in gone)
        locked = {i for r in lines for c in r["changes"] if c["op"] == "lock" and c["after"] for i in c["after"].get("events", [])}
        assert {i for c in replaced for i in c["after"]["superseded_by"]} <= locked | {c["target_id"] for c in changes if c["op"] == "supersede"}

    def test_the_result_is_as_good_as_analysing_the_file(self, session, tune):
        project = ProjectReader(session[2])
        hits = [(e.start_sec, e.drum) for e in events(project, "drum_hit")]
        for name in ("kick", "snare"):
            truth = np.array([t for t, d in tune.drums if d == name])
            got = np.array(sorted(t for t, d in hits if d == name))
            assert np.mean([np.min(np.abs(got - t)) < 0.05 for t in truth]) > 0.95
            assert np.mean([np.min(np.abs(truth - t)) < 0.05 for t in got]) > 0.9
        chords = events(project, "chord")
        middle = [((a + b) / 2, name) for a, b, name in tune.chords]
        right = [any(c.start_sec <= t < c.end_sec and c.symbol == name for c in chords) for t, name in middle]
        assert np.mean(right) > 0.85

    def test_the_log_answers_what_an_operator_asks(self, session):
        lines = log(session[2])
        assert len({x["session_id"] for x in lines}) == 1 and {x["entry_point"] for x in lines} == {"test"}
        by = {x["event"]: x for x in lines}
        assert {"session_started", "window_refined", "session_finished"} <= set(by)
        done = by["session_finished"]
        assert done["gaps"] == 0 and done["draft_latency_sec"]["p95"] < 3 and done["window_sec"]["p50"] > 0
        assert {"start_sec", "took_sec", "behind_sec", "hop_sec"} <= set(by["window_refined"])

    def test_listeners_hear_about_every_step(self, session):
        types = [m["type"] for m in session[1] if m["type"] != "analysis_progress"]
        assert types[0] == "listen_started" and types[-1] == "listen_finished"
        assert types.count("revision") >= 5


def test_a_slow_pass_b_drains_its_backlog_and_loses_nothing(tune, tmp_path):
    class Slow:
        def __init__(self, real):
            self.real = real

        def __getattr__(self, name):
            return getattr(self.real, name)

        def __call__(self, *args):
            time.sleep(4)  # at double speed this is more than Pass B can afford
            return self.real(*args)

    root = tmp_path / "slow.stemsight"
    s, _ = record(root, tune.audio, speed=8.0, refiner=Slow)
    check(root, tune.audio)
    windows = [x for x in log(root) if x["event"] == "window_refined"]
    assert max(w["behind_sec"] for w in windows) > 12 and windows[-1]["behind_sec"] == 0
    assert max(w["hop_sec"] for w in windows) == 9 and s.recorder.gaps == []
    assert s.recorder.spool.frames == tune.audio.shape[1]


def test_sound_that_the_device_loses_is_logged_and_replaced_by_silence(tune, tmp_path):
    x = tune.audio[:, : 14 * SR]
    root = tmp_path / "gap.stemsight"
    s, told = record(root, x, drops=[(5 * SR, 2048)])
    (gap,) = s.recorder.gaps
    assert gap.cause == "device" and gap.exact and gap.frames >= 2048
    silent = x.copy()
    silent[:, gap.start_sample : gap.start_sample + gap.frames] = 0
    project = check(root, silent)
    (d,) = [d for d in project.scene.diagnostics if d.code == "AUDIO_LOST"]
    assert (d.start_sample, d.end_sample) == (gap.start_sample, gap.start_sample + gap.frames)
    assert [m for m in told if m["type"] == "audio_gap"] and [e for e in log(root) if e["event"] == "audio_gap"]


@pytest.mark.models
@pytest.mark.parametrize("sound", ["silence", "noise", "hum"])
def test_no_words_from_silence_or_noise(sound, tmp_path):
    n = 14 * SR
    g, t = np.random.default_rng(0), np.arange(n) / SR
    x = {"silence": 0 * t, "noise": 0.05 * g.standard_normal(n), "hum": 0.2 * np.sin(2 * np.pi * 120 * t)}[sound]
    root = tmp_path / "x.stemsight"
    x = np.stack([x, x]).astype(np.float32)
    record(root, x, speech=True)
    project = check(root, x)
    said = [c for r in project.revisions() for c in r["changes"] if c["after"] and c["after"].get("type") == "speech"]
    assert said == [] and events(project, "speech") == []


WORDS = "good morning everyone please listen carefully to the second verse"
TIMES = [1.0, 1.5, 2.0, 2.8, 3.3, 3.8, 9.0, 9.3, 9.7, 10.2]


@pytest.mark.models
def test_live_words_appear_quickly_and_become_the_final_transcript(tmp_path):
    needs_speech_models()
    x = speech_at(WORDS, TIMES, 14).astype(np.float32)[None]
    root = tmp_path / "talk.stemsight"
    record(root, x, speed=1.0, speech=True)
    project = check(root, x)
    changes = [c for r in project.revisions() for c in r["changes"]]
    drafts = [c["after"] for c in changes if c["op"] == "add" and c["after"].get("type") == "speech" and c["after"]["status"] == "draft"]
    assert drafts and drafts[0]["source"] == "moonshine" and drafts[0]["content_trust"] == "untrusted"
    final = " ".join(e.text for e in events(project, "speech")).lower()
    heard = "".join(c for c in final if c.isalpha() or c == " ").split()
    assert sum(w in heard for w in WORDS.split()) >= 9 and len(heard) <= 12
    assert all(e.source != "moonshine" for e in events(project, "speech"))
    done = next(e for e in log(root) if e["event"] == "session_finished")
    assert done["word_latency_sec"]["p50"] < 2.0


def test_the_time_limit_ends_the_recording(tune, tmp_path):
    root = tmp_path / "x.stemsight"
    s, told = record(root, tune.audio, max_minutes=4 / 60, speed=2.0)
    check(root, tune.audio[:, : 4 * SR])
    assert told[-1]["stopped_by"] == "time_limit"


def test_a_window_that_cannot_be_analysed_stays_in_the_residual(tune, tmp_path):
    def broken(real):
        class Once:
            n = 0

            def __getattr__(self, name):
                return getattr(real, name)

            def __call__(self, mix, sr, start, settle, last):
                self.n += 1
                if self.n == 1:
                    return real._unexplained(mix, sr, start, settle, last, RuntimeError("boom"))
                return real(mix, sr, start, settle, last)

        return Once()

    root = tmp_path / "x.stemsight"
    x = tune.audio[:, : 20 * SR]
    record(root, x, refiner=broken)
    project = check(root, x)
    assert [d for d in project.scene.diagnostics if d.code == "WINDOW_FAILED"]


def test_very_short_recordings_work(tune, tmp_path):
    x = tune.audio[:, : SR // 2]
    record(tmp_path / "x.stemsight", x, speed=1.0)
    check(tmp_path / "x.stemsight", x)
