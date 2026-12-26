"""The one API behind the command line, and later the MCP server and the studio."""

import json

import numpy as np
import pytest
import soundfile as sf

from stemsight.audit.critique import Limits
from stemsight.engine.offline import Options
from stemsight.ingest.files import AudioFileError
from stemsight.models.weights import MANIFEST
from stemsight.plugins import (
    Availability,
    ConnectorPlugin,
    ContractViolation,
    ExporterPlugin,
    PluginError,
    PluginUnavailable,
    SeparatorPlugin,
)
from stemsight.plugins.registry import PluginEntry, PluginNotFound, discover
from stemsight.plugins.testing import sample_analysis
from stemsight.project import BundleError, is_project, save_project
from stemsight.service import SceneService
from tests.synth.audio import SR, song

FAST = Options(speech=False)


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("in") / "My Song (demo).wav"
    sf.write(path, 0.5 * song(120, sfx_at=None, repeats=1).audio.T, SR, subtype="PCM_24")
    return path


@pytest.fixture
def service():
    return SceneService(discover(entry_points=False, user_dir=None))


class NoAnswer(ExporterPlugin):
    """Third-party code that fails at the first question."""

    id, version, license, format_name = "no_answer", "1", "MIT", "x"

    @classmethod
    def availability(cls, ctx):
        raise OSError("no driver")

    def export(self, project, dest, ctx):
        return []


def add(service, kind, cls):
    service.registry.entries[kind, cls.id] = PluginEntry(kind, cls.id, "1", "MIT", "", "test", "here", cls)


@pytest.fixture(scope="module")
def run(recording, tmp_path_factory):
    service, messages = SceneService(discover(entry_points=False, user_dir=None)), []
    service.subscribe(messages.append)
    return service, messages, service.analyze(recording, tmp_path_factory.mktemp("out") / "song.stemsight", FAST)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return save_project(sample_analysis(), tmp_path_factory.mktemp("s") / "sample.stemsight")


class TestAnalyze:
    def test_the_result_is_a_complete_project(self, run):
        _, _, project = run
        assert project.verify() == [] and project.critique is not None
        source = project.scene.meta.capture_source
        assert (source.kind, source.name, source.codec) == ("file", "My Song (demo).wav", "wav/pcm_24")
        assert project.scene.project_id.startswith("my-song-demo-")

    def test_listeners_hear_about_every_step(self, run):
        _, messages, project = run
        kinds = [m["type"] for m in messages]
        assert kinds[0] == "analysis_started" and kinds[-1] == "analysis_finished" and set(kinds[1:-1]) == {"analysis_progress"}
        assert json.loads(json.dumps(messages)) == messages
        done = messages[-1]
        assert done["project_id"] == project.scene.project_id and is_project(project.root) and done["path"] == str(project.root)
        assert done["bpm"] == pytest.approx(120, rel=0.01) and done["events"]["drums"] > 20

    def test_the_default_place_is_the_current_folder(self, recording, service, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert service.target_for(recording) == tmp_path / "My Song (demo).stemsight"

    def test_an_occupied_target_is_refused_before_any_work(self, recording, run, service):
        heard = []
        service.subscribe(heard.append)
        with pytest.raises(BundleError, match="already exists"):
            service.analyze(recording, run[2].root, FAST)
        assert heard == []

    def test_a_failure_is_announced_and_raised(self, service, tmp_path):
        heard = []
        service.subscribe(heard.append)
        with pytest.raises(AudioFileError):
            service.analyze(tmp_path / "missing.wav", tmp_path / "x.stemsight", FAST)
        assert [m["type"] for m in heard] == ["analysis_started", "analysis_failed"] and "missing.wav" in heard[-1]["error"]
        assert not (tmp_path / "x.stemsight").exists()

    def test_repairs_to_a_damaged_file_are_on_record(self, service, tmp_path):
        x = 0.1 * np.sin(np.arange(SR) / 20).astype(np.float32)
        x[100] = np.nan
        sf.write(tmp_path / "nan.wav", x, SR, subtype="FLOAT")
        project = service.analyze(tmp_path / "nan.wav", tmp_path / "nan.stemsight", FAST)
        assert "1 non-finite" in next(d.message for d in project.scene.diagnostics if d.code == "AUDIO_REPAIRED")


class TestListeners:
    def test_a_broken_listener_is_dropped_and_reported(self, service):
        heard = []

        def broken(_):
            raise RuntimeError("full disk")

        service.subscribe(broken)
        service.subscribe(heard.append)
        service.publish("ping", n=1)
        service.publish("ping", n=2)
        assert [m["n"] for m in heard] == [1, 2]
        assert len(service.problems) == 1 and "full disk" in service.problems[0]

    def test_unsubscribing(self, service):
        heard = []
        stop = service.subscribe(heard.append)
        service.publish("ping")
        stop()
        stop()
        service.publish("ping")
        assert len(heard) == 1


class TestCritique:
    def test_the_saved_report_can_be_narrowed(self, run):
        service, _, project = run
        assert service.critique(project) == project.critique
        assert service.critique(project, checks=["hum"]).skipped_checks == []

    def test_new_limits_are_measured_from_the_files(self, run):
        service, _, project = run
        assert not service.critique(project, checks=["true_peak"]).findings
        assert service.critique(project, checks=["true_peak"], limits=Limits(true_peak_dbtp=-20)).findings

    def test_a_project_without_a_report_gets_one(self, service, sample):
        assert sample.critique is None
        assert service.critique(sample).project_id == sample.scene.project_id


class TestExport:
    def test_unknown_formats_list_what_exists(self, service, sample, tmp_path):
        with pytest.raises(PluginNotFound, match="available"):
            service.export(sample, "nope", tmp_path)

    def test_files_outside_the_destination_are_refused(self, service, sample, tmp_path):
        class Sneaky(ExporterPlugin):
            id, version, license, format_name = "sneaky", "1", "MIT", "x"

            def export(self, project, dest, ctx):
                return [dest / ".." / "elsewhere.txt"]

        add(service, "exporters", Sneaky)
        with pytest.raises(ContractViolation, match="outside"):
            service.export(sample, "sneaky", tmp_path / "out")

    def test_an_unavailable_exporter_says_why(self, service, sample, tmp_path):
        class Missing(ExporterPlugin):
            id, version, license, format_name = "missing", "1", "MIT", "x"

            @classmethod
            def availability(cls, ctx):
                return Availability(False, "needs a printer")

            def export(self, project, dest, ctx):
                return []

        add(service, "exporters", Missing)
        with pytest.raises(PluginUnavailable, match="printer"):
            service.export(sample, "missing", tmp_path / "out")

    def test_an_exporter_that_crashes_when_asked_says_so(self, service, sample, tmp_path):
        add(service, "exporters", NoAnswer)
        with pytest.raises(PluginUnavailable, match="no_answer.*OSError: no driver"):
            service.export(sample, "no_answer", tmp_path / "out")


class TestConnectors:
    def test_they_run_while_connected_and_stop_even_after_an_error(self, service):
        log = []

        class Wire(ConnectorPlugin):
            id, version, license = "wire", "1", "MIT"

            def start(self, service, ctx):
                log.append(("start", ctx.config["to"]))
                self.leave = service.subscribe(lambda m: log.append(m["type"]))

            def stop(self):
                self.leave()
                log.append("stop")

            def close(self):
                log.append("close")

        add(service, "connectors", Wire)
        with pytest.raises(ZeroDivisionError), service.connected(["wire"], {"to": "studio"}):
            service.publish("ping")
            raise ZeroDivisionError
        service.publish("ping")
        assert log == [("start", "studio"), "ping", "stop", "close"]


class TestDownloads:
    def test_nothing_is_needed_for_fast_mode_without_speech(self, tmp_path):
        assert SceneService(discover(entry_points=False, user_dir=None), tmp_path).downloads(FAST) == []

    def test_what_is_missing_is_listed_with_its_license(self, tmp_path, monkeypatch):
        pytest.importorskip("demucs")
        monkeypatch.setenv("STEMSIGHT_OFFLINE", "0")
        service = SceneService(discover(entry_points=False, user_dir=None), tmp_path)
        names = {w.name for w in service.downloads(Options(quality="deep", speech=False))}
        assert names == {"htdemucs.safetensors", "beat_this-final0.ckpt"}
        w = MANIFEST["htdemucs.safetensors"]
        path = tmp_path / "weights" / w.name
        path.parent.mkdir(parents=True)
        path.touch()
        with open(path, "wb") as f:
            f.truncate(w.size)
        assert {w.name for w in service.downloads(Options(quality="deep", speech=False))} == {"beat_this-final0.ckpt"}

    def test_speech_adds_one_whisper_model(self, tmp_path, monkeypatch):
        pytest.importorskip("faster_whisper")
        monkeypatch.setenv("STEMSIGHT_OFFLINE", "0")
        service = SceneService(discover(entry_points=False, user_dir=None), tmp_path)
        assert {w.name.split("/")[0] for w in service.downloads(Options())} == {"whisper-base-ct2"}

    def test_a_separator_that_crashes_when_asked_is_passed_over(self, service):
        class Broken(SeparatorPlugin):
            id, version, license, stem_roles = "broken", "1", "MIT", {}
            availability = NoAnswer.availability

            def separate(self, mix, ctx):
                return {}

        add(service, "separators", Broken)
        assert service.downloads(Options(separator="broken", speech=False)) == [], "the usual separator needs none"

    def test_a_plugin_that_cannot_name_its_downloads_never_gets_to_fetch_them(self, service):
        class Secretive(SeparatorPlugin):
            id, version, license, stem_roles = "secretive", "1", "MIT", {}

            @classmethod
            def downloads(cls, ctx):
                raise TypeError("oops")

            def separate(self, mix, ctx):
                return {}

        add(service, "separators", Secretive)
        with pytest.raises(PluginError, match="secretive.*TypeError: oops"):
            service.downloads(Options(separator="secretive", speech=False))
