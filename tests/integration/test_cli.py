"""The command line, as people and agents use it."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from stemsight.audit.critique import critique
from stemsight.cli import app
from stemsight.models.weights import MANIFEST
from stemsight.plugins.testing import sample_analysis
from stemsight.project import ProjectReader, read_float_wav, save_project, write_float_wav
from stemsight.views import compact
from tests.synth.audio import SR, song


def run(*args, **kw):
    r = CliRunner().invoke(app, [str(a) for a in args], **kw)
    if r.exception and not isinstance(r.exception, SystemExit):
        raise r.exception
    return r


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("in") / "demo.wav"
    sf.write(path, 0.5 * song(120, sfx_at=None, repeats=1).audio.T, SR, subtype="PCM_16")
    return path


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    a = sample_analysis()
    return save_project(a, tmp_path_factory.mktemp("s") / "sample.stemsight", critique=critique(a.scene, a.mix, a.audio)).root


@pytest.fixture(scope="module")
def analyzed(recording, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "demo.stemsight"
    return out, run("analyze", recording, "-o", out, "--no-speech")


class TestAnalyze:
    def test_it_saves_a_project_and_sums_it_up(self, analyzed):
        out, r = analyzed
        assert r.exit_code == 0, r.output
        assert ProjectReader(out).verify() == []
        assert "120.0 BPM · 4/4" in r.stdout and "TRACK" in r.stdout and "drums" in r.stdout
        assert "Kick and bass share" in r.stdout and f"stemsight show {out}" in r.stdout
        assert "--quality deep" in r.stdout, "people should hear about the better mode"
        assert "separating" in r.stderr and "separating" not in r.stdout, "progress must not end up in a pipe"
        assert "transcribing speech" not in r.stderr, "--no-speech only looks for voices"

    def test_it_never_replaces_a_project_unasked(self, analyzed, recording):
        out, _ = analyzed
        r = run("analyze", recording, "-o", out, "--no-speech")
        assert r.exit_code == 1 and "already exists" in r.stderr and "--force" in r.stderr
        assert run("analyze", recording, "-o", out, "--no-speech", "--force", "--quiet").exit_code == 0

    def test_the_next_command_can_be_pasted_even_with_spaces_in_the_name(self, recording, tmp_path):
        out = tmp_path / "my song.stemsight"
        assert f'stemsight show "{out}"' in run("analyze", recording, "-o", out, "--no-speech").stdout

    def test_json_for_programs(self, recording, tmp_path):
        r = run("analyze", recording, "-o", tmp_path / "x.stemsight", "--no-speech", "--json")
        data = json.loads(r.stdout)
        assert data["path"] == str(tmp_path / "x.stemsight") and data["events"]["drums"] > 20
        assert [f["check"] for f in data["critique"]["findings"]] == ["masking"] and isinstance(data["diagnostics"], list)

    def test_a_message_stream(self, recording, tmp_path):
        log = tmp_path / "log.jsonl"
        r = run("analyze", recording, "-o", tmp_path / "x.stemsight", "--no-speech", "-Q", "--connect", "jsonl_stream", "--set", f"jsonl_path={log}")
        assert r.exit_code == 0 and r.stdout == ""
        assert [json.loads(line)["type"] for line in log.read_text().splitlines()][:: 10**6] == ["analysis_started"]

    @pytest.mark.parametrize("name, says", [("missing.wav", "does not exist"), ("text.wav", "cannot decode")])
    def test_a_file_it_cannot_read_gives_one_clear_line(self, tmp_path, name, says):
        (tmp_path / "text.wav").write_text("not audio at all")
        r = run("analyze", tmp_path / name, "-o", tmp_path / "x", "--no-speech")
        assert r.exit_code == 1 and says in r.stderr and "Traceback" not in r.stderr and r.stdout == ""
        assert not (tmp_path / "x").exists()

    @pytest.mark.parametrize("args", [["--quality", "best"], ["--set", "novalue"], ["--separator", "nope"], ["--device", "gpu"]])
    def test_a_wrong_option_is_explained(self, recording, tmp_path, args):
        r = run("analyze", recording, "-o", tmp_path / "x", "--no-speech", *args)
        assert r.exit_code != 0 and args[1] in r.stderr


class TestDownloads:
    @pytest.fixture(autouse=True)
    def empty_cache(self, tmp_path, monkeypatch):
        pytest.importorskip("faster_whisper")
        monkeypatch.setenv("STEMSIGHT_CACHE", str(tmp_path / "cache"))
        monkeypatch.setenv("STEMSIGHT_OFFLINE", "0")

        def never(*_, **__):
            raise AssertionError("nothing may be downloaded without permission")

        monkeypatch.setattr("stemsight.models.weights._pull", never)

    def test_it_lists_size_and_license_and_stops_when_nobody_can_answer(self, recording, tmp_path):
        r = run("analyze", recording, "-o", tmp_path / "x")
        assert r.exit_code == 2 and "whisper-base-ct2" in r.stderr and "148 MB" in r.stderr and "MIT" in r.stderr
        assert "--yes" in r.stderr and "--no-speech" in r.stderr and not (tmp_path / "x").exists()

    def test_a_person_can_say_no(self, recording, tmp_path, monkeypatch):
        monkeypatch.setattr("stemsight.cli._someone_is_there", lambda: True)
        r = run("analyze", recording, "-o", tmp_path / "x", input="n\n")
        assert r.exit_code == 1 and not (tmp_path / "x").exists()

    def test_a_mistyped_model_is_explained(self, recording, tmp_path):
        r = run("analyze", recording, "-o", tmp_path / "x", "--transcriber", "faster_whisper", "--set", "asr_model=whisper-huge")
        assert r.exit_code == 1 and "whisper-huge" in r.stderr and "whisper-base-ct2" in r.stderr and len(r.stderr.splitlines()) == 1
        assert not (tmp_path / "x").exists()

    def test_the_missing_license_of_the_separation_model_is_spelled_out(self, recording, tmp_path):
        pytest.importorskip("demucs")
        r = run("analyze", recording, "-o", tmp_path / "x", "--quality", "deep", "--no-speech")
        assert r.exit_code == 2 and "htdemucs.safetensors" in r.stderr and "do not state a license" in r.stderr


class TestShow:
    def test_text(self, project):
        assert run("show", project).stdout.rstrip("\n") == compact(ProjectReader(project).scene)
        part = run("show", project, "--bars", "2-3", "--track", "bass").stdout
        assert "G2 x4" in part and "E2" not in part and "kick" not in part
        assert "BAR 3" in run("show", project, "--bars", "3").stdout

    def test_json(self, project):
        data = json.loads(run("show", project, "--bars", "1", "--track", "bass", "--json").stdout)
        assert data["meta"]["bpm"] == 120 and [t["name"] for t in data["tracks"]] == ["bass"]
        assert [e["midi_pitch"] for e in data["tracks"][0]["events"]] == [40] * 4

    @pytest.mark.parametrize("args, says", [(["--bars", "9-12"], "no bars 9-12"), (["--bars", "x"], "like 5 or 1-8"), (["--track", "guitar"], "tracks are drums"), (["--bars", "4-2"], "like 5 or 1-8")])
    def test_a_wrong_request_is_explained(self, project, args, says):
        r = run("show", project, *args)
        assert r.exit_code != 0 and says in r.stderr and r.stdout == ""

    def test_not_a_project(self, tmp_path):
        r = run("show", tmp_path)
        assert r.exit_code == 1 and "not a StemSight project" in r.stderr


class TestCritique:
    def test_text_and_json(self, project):
        assert "2 things to check" in run("critique", project).stdout
        data = json.loads(run("critique", project, "--json", "--check", "true_peak").stdout)
        assert [f["check"] for f in data["findings"]] == ["true_peak"]
        assert json.loads(run("critique", project, "--json", "--bars", "1-1", "--check", "true_peak").stdout)["findings"] == []
        assert json.loads(run("critique", project, "--json", "--min-severity", "error").stdout)["findings"] == []

    def test_limits(self, project):
        r = run("critique", project, "--check", "true_peak", "--limit", "true_peak_dbtp=3")
        assert "No mix faults found" in r.stdout
        r = run("critique", project, "--limit", "loud=3")
        assert r.exit_code != 0 and "hum_db" in r.stderr

    def test_unknown_check(self, project):
        r = run("critique", project, "--check", "loudness")
        assert r.exit_code != 0 and "true_peak" in r.stderr


def test_export(project, tmp_path):
    r = run("export", project, "-o", tmp_path / "midi")
    assert r.exit_code == 0 and str(tmp_path / "midi" / "tracks" / "bass.mid") in r.stdout.splitlines()
    r = run("export", project, "--format", "nope", "-o", tmp_path / "midi")
    assert r.exit_code == 1 and "midi_bundle" in r.stderr


def test_verify_finds_a_changed_file(project, tmp_path):
    r = run("verify", project)
    assert r.exit_code == 0 and "add up to the original" in r.stdout
    copy = tmp_path / "copy.stemsight"
    shutil.copytree(project, copy)
    x, sr = read_float_wav(copy / "stems/bass.wav")
    write_float_wav(copy / "stems/bass.wav", x + np.float32(1e-4), sr)
    r = run("verify", copy)
    assert r.exit_code == 1 and "null test failed" in r.stderr


def test_plugins_are_listed_with_their_state():
    r = run("plugin", "list")
    assert r.exit_code == 0 and all(name in r.stdout for name in ("dsp_hpss", "midnight", "doctor", "MIT", "ready"))
    assert "midnight" not in run("plugin", "list", "--kind", "separators").stdout


def test_a_plugin_that_crashes_when_asked_is_listed_with_the_reason(monkeypatch):
    from stemsight.plugins.registry import PluginEntry, discover
    from tests.integration.test_service import NoAnswer

    registry = discover(entry_points=False, user_dir=None)
    registry.entries["exporters", "no_answer"] = PluginEntry("exporters", "no_answer", "1", "MIT", "", "test", "here", NoAnswer)
    monkeypatch.setattr("stemsight.service.discover", lambda: registry)
    r = run("plugin", "list", "--kind", "exporters")
    assert r.exit_code == 0 and "midi_bundle" in r.stdout and "missing" in r.stdout and "no driver" in r.stdout


def test_commands_from_plugins_look_like_any_other():
    assert "doctor" in run("--help").stdout
    r = run("doctor", "--json")
    assert r.exit_code == 0 and json.loads(r.stdout)["ok"] is True


def test_the_installed_program():
    r = subprocess.run([sys.executable, "-m", "stemsight", "--version"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.startswith("StemSight ")
    r = subprocess.run([sys.executable, "-m", "stemsight", "nonsense"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "nonsense" in r.stderr


class TestSetup:
    """Fetches models in advance, because agents may not do it themselves."""

    @pytest.fixture
    def fetched(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STEMSIGHT_CACHE", str(tmp_path))
        monkeypatch.setenv("STEMSIGHT_OFFLINE", "0")
        got = []
        monkeypatch.setattr("stemsight.models.weights.fetch", lambda w, cache, progress: (got.append(w.name), progress(1.0)))
        monkeypatch.setattr("stemsight.service.SceneService.downloads", lambda self, options, live=None: [MANIFEST["htdemucs.safetensors"]] if options.quality == "deep" and not got else [])
        return got

    def test_nothing_is_fetched_before_somebody_agreed(self, fetched):
        r = run("setup", "--quality", "deep")
        assert r.exit_code == 2 and fetched == [] and "htdemucs" in r.stderr and "84 MB" in r.stderr and "license not stated" in r.stderr
        assert "--yes" in r.stderr and "--no-speech" not in r.stderr, "setup has no such option"

    def test_with_consent_it_fetches_exactly_that(self, fetched):
        r = run("setup", "--quality", "deep", "--yes")
        assert r.exit_code == 0 and fetched == ["htdemucs.safetensors"] and "Everything is here" in r.stdout

    def test_when_nothing_is_missing(self, fetched):
        r = run("setup")
        assert r.exit_code == 0 and fetched == [] and "Everything is here" in r.stdout


def test_an_agent_server_refuses_a_folder_that_is_not_there(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMSIGHT_CONFIG", str(tmp_path / "config.toml"))
    r = run("mcp", "--allow", tmp_path / "missing")
    assert r.exit_code == 1 and "missing" in r.stderr and r.stdout == ""
