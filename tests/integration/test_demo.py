"""`stemsight demo`: a project whose every part is known, because this program played it."""

import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from stemsight.audit.critique import critique
from stemsight.demo import WORDS, build
from stemsight.folders import Folders
from stemsight.plugins.registry import discover
from stemsight.service import SceneService


@pytest.fixture(scope="module")
def demo():
    return build()


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    folder = tmp_path_factory.mktemp("d")
    service = SceneService(discover(entry_points=False, user_dir=None), folders=Folders.of([folder]))
    return service.demo(), folder, service


def events(scene, kind, track=None):
    return [e for t in scene.tracks for e in t.events if e.type == kind and track in (None, t.name)]


def test_every_kind_of_event_is_there(demo):
    s = demo.scene
    assert {t.name for t in s.tracks} == {"drums", "bass", "chords_harmony", "melody_lead", "vocals", "sfx_foley", "residual"}
    for kind in ("note", "chord", "drum_hit", "sfx", "speech", "unclassified"):
        assert events(s, kind), kind
    assert {x.label for x in s.timeline_sections} >= {"intro", "verse", "chorus", "outro"} and s.meta.bpm == 104 and s.meta.key.tonic == "E"


def test_nothing_is_lost_and_what_nobody_named_is_shown(demo):
    a = demo.scene.residual_audit
    assert a.null_test.passed and 0 < a.residual_pct < 3 and a.event_coverage_pct > 95
    (strange,) = events(demo.scene, "unclassified", "residual")
    assert strange.start_sec > 10


def test_the_words_are_where_the_voice_is(demo):
    said = events(demo.scene, "speech")
    assert [w.text for e in said for w in e.words] == [w for line in WORDS for w in line.split()]
    voice, sr = demo.audio["vocals"], demo.sample_rate
    whole = float((voice**2).sum())
    inside = sum(float((voice[:, w.start_sample : w.end_sample] ** 2).sum()) for e in said for w in e.words)
    assert inside > 0.97 * whole > 0
    for e in said:
        for w in e.words:
            assert np.abs(voice[:, w.start_sample : w.end_sample]).max() > 0.02, w.text
        assert e.prosody is not None and e.content_trust == "untrusted" and sr == 44100


def test_the_planted_fault_is_found_where_it_was_put(demo):
    report = critique(demo.scene, demo.mix, demo.audio)
    (fault,) = [f for f in report.findings if f.check == "masking"]
    chorus = next(s for s in demo.scene.timeline_sections if s.label == "chorus")
    assert chorus.bar_start <= fault.bar_start and fault.bar_end <= chorus.bar_end and set(fault.tracks) == {"drums", "bass"}
    assert [f.check for f in report.findings] == ["masking"], "nothing else is wrong with it"


def test_drum_hits_are_audible_where_they_are_written(demo):
    x, sr = np.abs(demo.audio["drums"]).max(0), demo.sample_rate
    for e in events(demo.scene, "drum_hit"):
        assert x[e.start_sample : e.start_sample + sr // 50].max() > 0.005


def test_it_says_that_it_is_a_demo(demo):
    s = demo.scene
    assert "demo" in s.meta.capture_source.name and {e.source for t in s.tracks if t.name != "residual" for e in t.events} == {"demo"}
    assert [d.code for d in s.diagnostics] == ["DEMO"]


def test_every_run_makes_the_same(demo):
    again = build()
    assert np.array_equal(again.mix, demo.mix) and again.scene == demo.scene


def test_the_service_saves_it_with_the_sound_as_one_file(saved):
    project, folder, _ = saved
    assert project.root == folder / "demo.stemsight" and project.verify() == [] and project.critique.findings
    x, sr = sf.read(folder / "demo.wav", dtype="float32")
    assert sr == 44100 and np.array_equal(x.T, project.original().samples)


def test_doing_it_again_changes_nothing_else(saved):
    project, folder, service = saved
    (project.root / "renders").mkdir(exist_ok=True)
    (project.root / "renders" / "mine.txt").write_text("keep")
    assert service.demo().scene == project.scene and (folder / "demo.stemsight" / "renders" / "mine.txt").read_text() == "keep"


def test_it_never_replaces_somebody_elses_files(tmp_path):
    service = SceneService(discover(entry_points=False, user_dir=None), folders=Folders.of([tmp_path]))
    (tmp_path / "demo.wav").write_text("my own recording")
    project = service.demo()
    assert (tmp_path / "demo.wav").read_text() == "my own recording" and project.root.name == "demo-2.stemsight" and (tmp_path / "demo-2.wav").exists()


@pytest.mark.parametrize("exporter", ["midi_bundle", "stems_midi", "daw_markers", "captions", "agent_packet"])
def test_every_exporter_has_something_to_write(saved, exporter):
    project, _, service = saved
    assert service.export(project, exporter)


def test_the_command(tmp_path):
    out = subprocess.run([sys.executable, "-m", "stemsight", "demo", "-o", str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "stemsight ui" in out.stdout and "masking" in out.stdout.lower(), out.stderr
    assert json.loads((tmp_path / "demo.stemsight" / "scene.json").read_text())["project_id"].startswith("demo")
