"""`stemsight listen`, its permission, and voice commands. No test here opens a microphone."""

import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import soundfile as sf
import soxr

from stemsight.live.session import LiveOptions
from stemsight.live.simulate import Simulated
from stemsight.project import BundleError, ProjectReader, read_float_wav
from stemsight.service import MicrophoneOff, SceneService
from stemsight.settings import SettingsError, allow_microphone, settings_path
from tests.integration.test_cli import run
from tests.integration.test_live import log
from tests.synth.audio import SR, song
from tests.synth.live import needs_speech_models, record, registry
from tests.unit.test_wake import said


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMSIGHT_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr("stemsight.live.microphone._portaudio", lambda: pytest.fail("a test tried to open the microphone"))


@pytest.fixture
def service():
    return SceneService(registry())


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    path = tmp_path_factory.mktemp("in") / "loop.wav"
    sf.write(path, song(120, sfx_at=None).audio[:, : 6 * SR].T, SR, subtype="FLOAT")
    return path


class TestPermission:
    def test_the_microphone_stays_off_until_it_is_allowed(self, service, tmp_path):
        with pytest.raises(MicrophoneOff, match=r"allowed = true"):
            service.listen(tmp_path / "x.stemsight")
        assert not (tmp_path / "x.stemsight").exists()

    def test_nobody_can_get_around_it_by_bringing_their_own(self, service, tmp_path):
        from stemsight.live.microphone import Microphone

        mic = Microphone.__new__(Microphone)
        with pytest.raises(MicrophoneOff):
            service.listen(tmp_path / "x.stemsight", source=mic)

    def test_a_broken_settings_file_is_no_permission(self, service, tmp_path):
        settings_path().write_text("[microphone]\nallowed = yes\n")
        with pytest.raises(SettingsError):
            service.listen(tmp_path / "x.stemsight")

    def test_the_limit_from_the_settings_cannot_be_raised_by_a_caller(self, service, tmp_path):
        allow_microphone()
        with pytest.raises(MicrophoneOff, match="30 minutes"):
            service.listen(tmp_path / "x.stemsight", live=LiveOptions(max_minutes=31))
        with pytest.raises(MicrophoneOff, match="30 minutes"):
            service.listen(tmp_path / "x.stemsight", live=LiveOptions(max_minutes=None))

    def test_a_program_without_a_person_cannot_turn_it_on(self, tmp_path):
        r = run("listen", "-o", tmp_path / "x.stemsight", "--no-speech")
        assert r.exit_code == 2 and "allowed = true" in r.stderr and str(settings_path()) in r.stderr
        assert not settings_path().exists(), "asking must not create the file"

    def test_a_person_is_asked_once(self, tmp_path, monkeypatch):
        monkeypatch.setattr("stemsight.cli._someone_is_there", lambda: True)
        assert run("listen", "-o", tmp_path / "x.stemsight", "--no-speech", input="n\n").exit_code == 1
        assert not settings_path().exists()

    def test_yes_downloads_models_but_never_allows_the_microphone(self, tmp_path):
        r = run("listen", "-o", tmp_path / "x.stemsight", "--no-speech", "--yes")
        assert r.exit_code == 2 and not settings_path().exists()


class TestCommandLine:
    def test_a_simulated_recording_becomes_a_project(self, short, tmp_path):
        out = tmp_path / "x.stemsight"
        r = run("listen", "--simulate", short, "-o", out, "--no-speech")
        assert r.exit_code == 0, r.output
        project = ProjectReader(out)
        assert project.verify() == [] and project.scene.meta.capture_source.kind == "file"
        assert "Saved in" in r.stdout and "no sound was lost" in r.stdout
        assert run("verify", out).exit_code == 0

    def test_json(self, short, tmp_path):
        r = run("listen", "--simulate", short, "-o", tmp_path / "x.stemsight", "--no-speech", "--json", "--quiet")
        facts = json.loads(r.stdout)
        assert facts["gaps"] == 0 and facts["duration_sec"] == 6 and facts["window_sec"]["n"] >= 1

    def test_it_never_replaces_a_project_unasked(self, short, tmp_path):
        out = tmp_path / "x.stemsight"
        out.mkdir()
        assert "already exists" in run("listen", "--simulate", short, "-o", out, "--no-speech").stderr
        assert "will not be replaced" in run("listen", "--simulate", short, "-o", out, "--no-speech", "--force").stderr

    def test_ctrl_c_stops_the_recording_and_still_finishes_it(self, tmp_path):
        path, out = tmp_path / "long.wav", tmp_path / "x.stemsight"
        sf.write(path, song(120, sfx_at=None, repeats=8).audio.T, SR, subtype="FLOAT")
        p = started(path, out)
        wait_for(out, 4 * SR)
        p.send_signal(signal.SIGINT)
        _, err = p.communicate(timeout=90)
        assert p.returncode == 0, err
        project = ProjectReader(out)
        assert project.verify() == [] and project.scene.meta.refinement_status == "locked" and 4 < project.scene.meta.duration_sec < 30
        assert log(out)[-1]["stopped_by"] == "user"

    def test_a_killed_recording_keeps_its_sound(self, tmp_path):
        path, out = tmp_path / "long.wav", tmp_path / "x.stemsight"
        x = song(120, sfx_at=None, repeats=8).audio
        sf.write(path, x.T, SR, subtype="FLOAT")
        p = started(path, out)
        heard = wait_for(out, 4 * SR)
        p.kill()
        p.communicate()
        kept, rate = read_float_wav(out / "original.wav")
        assert rate == SR and kept.shape[1] >= heard and np.array_equal(kept, x[:, : kept.shape[1]])
        project = ProjectReader(out)
        problems, test = project.check()
        assert problems == [] and test.passed and project.scene.meta.refinement_status != "locked"


def started(path, out):
    env = {**os.environ, "STEMSIGHT_OFFLINE": "1"}
    return subprocess.Popen([sys.executable, "-m", "stemsight", "listen", "--simulate", str(path), "-o", str(out), "--no-speech", "--quiet"], env=env, stderr=subprocess.PIPE, text=True)


def wait_for(out, frames):
    end = time.monotonic() + 60
    while time.monotonic() < end:
        size = (out / "original.wav").stat().st_size if (out / "original.wav").exists() else 0
        if (size - 58) // 8 >= frames and (out / "scene.json").exists():
            return (size - 58) // 8
        time.sleep(0.05)
    raise AssertionError("nothing was recorded")


class TestService:
    def test_messages_and_the_default_name(self, service, short, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        told = []
        service.subscribe(told.append)
        x = song(120, sfx_at=None).audio[:, : 2 * SR]
        from stemsight.engine.offline import Options

        project = service.listen(options=Options(speech=False), source=Simulated(x, SR, speed=2))
        assert project.root.parent.resolve() == tmp_path.resolve() and project.root.name.startswith("recording-")
        assert {"listen_started", "revision", "listen_finished"} <= {m["type"] for m in told} and json.dumps(told)
        assert service.session is None

    def test_a_failed_start_brings_the_old_project_back(self, service, tmp_path):
        from stemsight.engine.offline import Options

        out = tmp_path / "x.stemsight"
        x = song(120, sfx_at=None).audio[:, :SR]
        service.listen(out, Options(speech=False), source=Simulated(x, SR, speed=4))
        kept = (out / "scene.json").read_bytes()

        class Dead(Simulated):
            def start(self, callback, ended):
                raise OSError("unplugged")

        with pytest.raises(OSError, match="unplugged"):
            service.listen(out, Options(speech=False), source=Dead(x, SR), overwrite=True)
        assert (out / "scene.json").read_bytes() == kept and [p.name for p in tmp_path.iterdir() if "x.stemsight" in p.name] == ["x.stemsight"]
        with pytest.raises(BundleError, match="already exists"):
            service.listen(out, source=Simulated(x, SR))


def talk(text, before=1.0, after=14.0, music=0.0):
    x = soxr.resample(said(text, "Samantha"), 16000, SR)
    y = np.concatenate([np.zeros(round(before * SR)), 0.7 * x, np.zeros(round(after * SR))]).astype(np.float32)
    y += 0.0005 * np.random.default_rng(0).standard_normal(len(y)).astype(np.float32)
    if music:
        band = song(100, sfx_at=None, repeats=3).audio.mean(0)
        y += music * np.resize(band, len(y)).astype(np.float32)
    return y[None]


@pytest.mark.models
class TestVoiceCommands:
    @pytest.fixture(autouse=True)
    def models(self):
        needs_speech_models()

    def go(self, tmp_path, x, **options):
        root = tmp_path / "x.stemsight"
        s, told = record(root, x, speed=1.0, voice_commands=True, **options)
        assert ProjectReader(root).verify() == []
        text = (root / "log.jsonl").read_text("utf-8").lower()
        assert "listening" not in text and "delete" not in text, "spoken words must not end up in the log"
        return s, [m for m in told if m["type"] == "voice_command"], [e for e in log(root) if e["event"] == "voice_command"]

    def test_stop_listening_stops_the_recording(self, tmp_path):
        s, (m,), (line,) = self.go(tmp_path, talk("Hey StemSight, stop listening."))
        assert s.stopped_by == "voice_command" and s.scene.original.frames < 9 * SR
        assert m["accepted"] and m["action"] == "stop" and m["content_trust"] == "untrusted" and line["by"] == "wake_phrase"

    def test_the_same_words_inside_music_do_nothing(self, tmp_path):
        x = talk("Hey StemSight, stop listening.", after=5, music=0.35)
        s, told, _ = self.go(tmp_path, x)
        assert s.stopped_by != "voice_command" and s.scene.original.frames == x.shape[1]
        assert all(not m["accepted"] and m["text"] is None for m in told)

    def test_the_same_words_from_a_file_do_nothing(self, tmp_path):
        x = talk("Hey StemSight, stop listening.", after=4)
        s, (m,), _ = self.go(tmp_path, x, kind="file")
        assert s.scene.original.frames == x.shape[1] and m["reason"] == "not_a_microphone"

    def test_ordinary_talk_does_nothing(self, tmp_path):
        x = talk("Please stop listening to that song and delete it.", after=3)
        s, told, lines = self.go(tmp_path, x)
        assert told == [] and lines == [] and s.scene.original.frames == x.shape[1]

    def test_without_the_wake_model_the_enter_key_works(self, tmp_path, monkeypatch):
        from stemsight.plugins import PluginUnavailable

        def missing(*a):
            raise PluginUnavailable("the wake phrase needs sherpa-onnx")

        monkeypatch.setattr("stemsight.live.session.WakeWord", missing)

        def press(s, told):
            real = s._on_audio

            def heard(frames):
                real(frames)
                if frames > 0.5 * SR and not s.gate._armed and not getattr(s, "pressed", False):
                    s.pressed = True
                    s.arm()

            s._on_audio = heard

        s, (m,), _ = self.go(tmp_path, talk("Stop listening."), before=press)
        assert m["by"] == "key" and s.stopped_by == "voice_command" and [d for d in s.scene.diagnostics if d.code == "NO_WAKE_PHRASE"]
