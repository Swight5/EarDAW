import json
import sys

import pytest

from stemsight.plugins import Availability
from stemsight.plugins.registry import PluginProblem, discover
from stemsight.plugins.testing import CommandContract, load_plugin
from stemsight.service import SceneService


class TestPlugin(CommandContract):
    plugin_cls = load_plugin(__file__)

    @pytest.fixture
    def service(self, tmp_path):
        return SceneService(discover(entry_points=False, user_dir=None), tmp_path)

    def test_it_reports_what_works_and_what_is_missing(self, plugin, service, capsys):
        assert plugin.run([], service, service.context()) == 0
        text = capsys.readouterr().out
        assert text.startswith("StemSight ") and "Python 3." in text
        assert "ok       fast analysis" in text and "not downloaded" in text and "whisper-base-ct2" in text
        assert "license not stated" in text, "people should know before they download"

    def test_it_says_whether_m4a_files_can_be_read(self, plugin, service, capsys, monkeypatch):
        monkeypatch.setattr("stemsight.ingest.files.converters", lambda: ["afconvert", "ffmpeg"])
        plugin.run([], service, service.context())
        assert "ok       M4A and video   through afconvert" in capsys.readouterr().out
        monkeypatch.setattr("stemsight.ingest.files.converters", lambda: [])
        assert plugin.run([], service, service.context()) == 0, "WAV, FLAC, OGG and MP3 still work"
        assert "missing  M4A and video   install ffmpeg, or run: pip install 'stemsight[media]'" in capsys.readouterr().out

    def test_it_says_which_part_of_the_deep_analysis_runs_where(self, plugin, service, capsys, monkeypatch):
        """Only the separation uses the GPU. The beat tracker always runs on the CPU."""
        monkeypatch.setattr("stemsight.engine.offline.devices", lambda: ["cuda", "cpu"])
        monkeypatch.setattr(sys.modules[type(plugin).__module__], "find_spec", lambda name: object())
        monkeypatch.setattr(service.registry.get("separators", "htdemucs"), "availability", classmethod(lambda cls, ctx: Availability(True)))
        plugin.run([], service, service.context())
        assert "ok       deep analysis   htdemucs on cuda, beat_this on cpu" in capsys.readouterr().out

    def test_a_broken_plugin_makes_it_fail(self, plugin, service, capsys):
        service.registry.problems.append(PluginProblem("exporters", "/somewhere/bad", "SyntaxError: nope"))
        assert plugin.run([], service, service.context()) == 1
        text = capsys.readouterr().out
        assert "problem" in text and "/somewhere/bad" in text and "nope" in text

    def test_a_recognizer_that_crashes_when_asked_is_reported(self, plugin, service, capsys, monkeypatch):
        def crash(ctx):
            raise OSError("no driver")

        for entry in service.registry.list("asr_dictation"):
            monkeypatch.setattr(entry.cls, "availability", crash)
        assert plugin.run([], service, service.context()) == 0
        assert "missing  speech" in (text := capsys.readouterr().out) and "OSError: no driver" in text

    def test_it_says_what_agents_may_use(self, plugin, service, capsys, monkeypatch, tmp_path):
        monkeypatch.setenv("STEMSIGHT_CONFIG", str(tmp_path / "config.toml"))
        plugin.run([], service, service.context())
        assert "~/StemSight" in capsys.readouterr().out
        (tmp_path / "config.toml").write_text(f'[files]\nfolders = ["{tmp_path}"]\n')
        plugin.run([], service, service.context())
        assert f"stemsight mcp may use {tmp_path}" in capsys.readouterr().out

    def test_it_says_which_connectors_work_and_why_others_do_not(self, plugin, service, capsys, monkeypatch, tmp_path):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))
        plugin.run([], service, service.context())
        out = capsys.readouterr().out
        assert "jsonl_stream" in out and "github.com/Leonxlnx/earshot" in out

    def test_for_programs(self, plugin, service, capsys):
        plugin.run(["--json"], service, service.context())
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] is True and {c["name"] for c in report["checks"]} >= {"fast analysis", "deep analysis", "speech"}
