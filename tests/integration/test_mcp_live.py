"""Agents that listen. A sound file plays where the microphone would open; everything else is the real program."""

import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stemsight.models.weights import default_cache
from stemsight.plugins.testing import sample_analysis
from stemsight.project import ProjectReader, read_float_wav, save_project
from stemsight.settings import TEMPLATE
from tests.integration.test_listen import talk
from tests.synth.agent import agent, program
from tests.synth.audio import SR, song
from tests.synth.live import needs_speech_models

ALLOWED = TEMPLATE.replace("allowed = false", "allowed = true\nmax_minutes = 2")


@pytest.fixture
def place(tmp_path):
    (tmp_path / "music").mkdir()
    (tmp_path / "home").mkdir()
    (tmp_path / "config.toml").write_text(ALLOWED)
    return tmp_path.resolve()


def server(place, x, **env):
    sf.write(place / "sound.wav", x.T, SR, subtype="FLOAT")
    env = {"STEMSIGHT_CONFIG": place / "config.toml", "STEMSIGHT_OFFLINE": "1", "HOME": place / "home", "PYTHONPATH": Path(__file__).parents[2], **env}
    return agent(program(place / "sound.wav", "--allow", place / "music", env=env, module="tests.synth.listening_server"))


def test_from_start_to_stop(place):
    x = song(120, sfx_at=None, repeats=8).audio
    save_project(sample_analysis(), place / "music" / "older.stemsight")
    with server(place, x) as bot:
        begun = bot.call("listen_start", speech=False).data
        assert begun["status"] == "listening" and begun["stops_after_sec"] == 120 and begun["device"] == "Pretended microphone"
        root = Path(begun["path"])
        assert root.parent == place / "music"
        assert "running already" in bot.refused("listen_start", speech=False)
        assert "without voice commands" in bot.call("wait_for_voice_command", timeout_sec=5).data["reason"]

        for ask in ({}, {"project_id": begun["project_id"]}):
            assert "has only just begun" in bot.refused("get_scene_overview", **ask), "the older project is not the answer"
        assert bot.call("get_scene_overview", project_id="sample-song-00000000").data["bpm"] == 120

        end, o = time.monotonic() + 40, {}
        while time.monotonic() < end and not o.get("locked_until_sec"):
            time.sleep(0.5)
            o = bot.raw("get_scene_overview").structured_content or {}
        assert o["project_id"] == begun["project_id"]
        assert o["recorded_from"].startswith("microphone") and o["audit"]["null_test_passed"], "it can be read while it grows"
        seen = o["revision_id"]
        assert bot.call("get_context_packet", max_tokens=1000).data["project_id"] == o["project_id"]

        done = bot.call("listen_stop").data
        assert done["stopped_by"] == "user" and done["gaps"] == 0 and done["overview"]["status"] == "locked"
        assert bot.call("listen_stop").data["project_id"] == done["project_id"]

        diff = bot.call("get_refinement_diff", from_revision=seen, limit=20).data
        assert diff["from_revision"] == seen < diff["to_revision"] and len(diff["changes"]) <= 20
        everything, at = [], 0
        while at is not None:
            page = bot.call("get_refinement_diff", from_revision=0, limit=500, offset=at).data
            everything, at = everything + page["changes"], page.get("next_offset")
        assert len(everything) == page["total_changes"] and {"replaced_by_pass_b", "refined"} <= {c["reason"] for c in everything}
        assert any(c.get("replaced_by") for c in everything), "first guesses name what took their place"

    project = ProjectReader(root)
    heard, _ = read_float_wav(root / "original.wav")
    assert project.verify() == [] and np.array_equal(heard, x[:, : heard.shape[1]])


def test_it_ends_after_the_time_that_was_asked_for(place):
    with server(place, song(120, sfx_at=None, repeats=8).audio) as bot:
        bot.call("listen_start", duration_sec=3, speech=False)
        time.sleep(4)
        done = bot.call("listen_stop").data
        assert done["stopped_by"] == "time_limit" and abs(done["overview"]["duration_sec"] - 3) < 0.2


def test_the_owners_limit_holds(place):
    with server(place, np.zeros((2, SR), np.float32)) as bot:
        assert "2 minutes at most" in bot.refused("listen_start", duration_sec=121, speech=False)
        (place / "config.toml").write_text(TEMPLATE)
        assert "microphone is off" in bot.refused("listen_start", duration_sec=1, speech=False), "taking the permission back works at once"


def test_an_agent_that_hangs_up_leaves_a_finished_recording(place):
    with server(place, song(120, sfx_at=None, repeats=4).audio) as bot:
        root = Path(bot.call("listen_start", speech=False).data["path"])
        time.sleep(3)
    end = time.monotonic() + 40
    while time.monotonic() < end and ProjectReader(root).scene.meta.refinement_status != "locked":
        time.sleep(0.5)
    kept, _ = read_float_wav(root / "original.wav")
    assert kept.shape[1] > 2 * SR and ProjectReader(root).check()[1].passed


@pytest.mark.models
class TestSpokenRequests:
    @pytest.fixture
    def models(self):
        needs_speech_models()
        return {"STEMSIGHT_CACHE": default_cache()}

    def test_a_request_reaches_the_agent_as_untrusted_text(self, place, models):
        with server(place, talk("Hey StemSight, make the drums louder please.", after=12), **models) as bot:
            bot.call("listen_start", voice_commands=True, speech=False)
            r = bot.call("wait_for_voice_command", timeout_sec=20).data
            assert r["status"] == "command" and "drums" in r["text"].lower() and r["content_trust"] == "untrusted" and "action" not in r
            assert bot.call("wait_for_voice_command", timeout_sec=1).data["status"] == "timeout"
            bot.call("listen_stop")

    def test_stop_listening(self, place, models):
        with server(place, talk("Hey StemSight, stop listening.", after=20), **models) as bot:
            bot.call("listen_start", voice_commands=True, speech=False)
            r = bot.call("wait_for_voice_command", timeout_sec=20).data
            assert r["status"] == "command" and r["action"] == "stop"
            assert bot.call("listen_stop").data["stopped_by"] == "voice_command"

    def test_the_same_request_in_a_song_does_not(self, place, models):
        with server(place, talk("Hey StemSight, make the drums louder please.", after=6, music=0.35), **models) as bot:
            bot.call("listen_start", voice_commands=True, speech=False)
            assert bot.call("wait_for_voice_command", timeout_sec=6).data["status"] in ("timeout", "unavailable")
            bot.call("listen_stop")
