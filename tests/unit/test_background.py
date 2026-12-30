"""A recording that runs behind a front end: it starts or says why not, ends once, and hands over every request once."""

import threading
import time

import pytest

from eardaw.live.background import Background
from eardaw.live.session import LiveOptions
from eardaw.plugins import PluginError
from eardaw.service import MicrophoneOff
from eardaw.settings import Settings


class Service:
    """Stands in for SceneService: records until told to stop."""

    def __init__(self, allowed=True, fails=None, deaf=None):
        self.allowed, self.fails, self.deaf, self.listeners, self.session = allowed, fails, deaf, [], None
        self.over = threading.Event()

    def subscribe(self, listener):
        self.listeners.append(listener)

    def publish(self, type, **what):
        for listener in self.listeners:
            listener({"type": type, **what})

    def check_microphone(self, live):
        if not self.allowed:
            raise MicrophoneOff("the microphone is off")
        return Settings(microphone_allowed=True)

    def listen(self, target=None, options=None, live=None, source=None, device=None, entry_point="library"):
        self.publish("analysis_progress", stage="loading models", fraction=0)
        if self.fails == "before":
            raise PluginError("no such device")
        self.session = self
        self.publish("listen_started", path="/x", project_id="live-1", device=device or "Mic", sample_rate=44100, max_minutes=live.max_minutes, no_commands=self.deaf)
        self.over.wait(10)
        self.session = None
        if self.fails == "later":
            raise PluginError("the disk is full")
        self.publish("listen_finished", path="/x", project_id="live-1", stopped_by="user", duration_sec=3.0)
        return "project"

    def stop(self):
        self.over.set()


LIVE = LiveOptions(max_minutes=1, voice_commands=True)


@pytest.fixture
def service():
    s = Service()
    yield s
    s.over.set()


def heard(service, text="turn it up", accepted=False, reason="unknown_command", action=None):
    service.publish("voice_command", accepted=accepted, action=action, by="wake_phrase", reason=reason, at_sec=1.0, text=text, content_trust="untrusted")


class TestStarting:
    @pytest.fixture
    def slow_to_end(self, monkeypatch):
        """A thread is still alive for a moment after its work is done. On a busy computer, that moment is long."""
        real = Background._run
        monkeypatch.setattr(Background, "_run", lambda self, *a: (real(self, *a), time.sleep(0.5)))

    def test_after_a_failure_the_next_try_is_not_refused(self, slow_to_end):
        b = Background(Service(fails="before"))
        for _ in range(2):
            with pytest.raises(PluginError, match="no such device"):
                b.start(live=LIVE)
            assert not b.running

    def test_a_recording_that_ends_before_it_begins_keeps_nobody_waiting(self, slow_to_end, monkeypatch):
        b, said = Background(service := Service()), []
        monkeypatch.setattr(service, "listen", lambda *a, **k: None)

        def start():
            try:
                b.start(live=LIVE)
            except PluginError as e:
                said.append(str(e))

        t = threading.Thread(target=start, daemon=True)
        t.start()
        t.join(5)
        assert said == ["the recording ended before it began"]

    def test_it_returns_as_soon_as_the_device_is_open(self, service):
        b = Background(service)
        assert b.start(live=LIVE)["device"] == "Mic" and b.running

    def test_without_permission_nothing_starts(self):
        service = Service(allowed=False)
        b = Background(service)
        with pytest.raises(MicrophoneOff):
            b.start(live=LIVE)
        assert not b.running and service.session is None

    def test_a_failure_on_the_way_is_the_answer(self):
        b = Background(Service(fails="before"))
        with pytest.raises(PluginError, match="no such device"):
            b.start(live=LIVE)
        assert not b.running

    def test_one_at_a_time(self, service):
        b = Background(service)
        b.start(live=LIVE)
        with pytest.raises(PluginError, match="running already"):
            b.start(live=LIVE)

    def test_again_after_the_end(self, service):
        b = Background(service)
        b.start(live=LIVE)
        b.stop()
        service.over.clear()
        assert b.start(live=LIVE)


class TestStopping:
    def test_the_finished_project_and_its_facts(self, service):
        b = Background(service)
        b.start(live=LIVE)
        project, facts = b.stop()
        assert project == "project" and facts["project_id"] == "live-1" and not b.running

    def test_a_recording_that_ended_by_itself_is_still_handed_over(self, service):
        b = Background(service)
        b.start(live=LIVE)
        service.over.set()
        time.sleep(0.05)
        assert b.stop()[0] == "project"
        assert b.stop()[0] == "project", "asking twice is no mistake"

    def test_nothing_to_stop(self, service):
        with pytest.raises(PluginError, match="nothing is being recorded"):
            Background(service).stop()

    def test_a_failure_while_recording(self):
        service = Service(fails="later")
        b = Background(service)
        b.start(live=LIVE)
        with pytest.raises(PluginError, match="disk is full"):
            b.stop()

    def test_closing_waits_for_the_end(self, service):
        b = Background(service)
        b.start(live=LIVE)
        b.close()
        assert not b.running


class TestRequests:
    def test_a_request_is_handed_over_once(self, service):
        b = Background(service)
        b.start(live=LIVE)
        threading.Timer(0.05, heard, (service,)).start()
        assert b.wait_command(5)["text"] == "turn it up"
        assert b.wait_command(0.05) is None

    def test_one_that_came_before_anybody_waited(self, service):
        b = Background(service)
        b.start(live=LIVE)
        heard(service, "first"), heard(service, "second")
        assert [b.wait_command(1)["text"], b.wait_command(1)["text"]] == ["first", "second"]

    def test_what_did_not_come_from_the_user_is_not_handed_over(self, service):
        b = Background(service)
        b.start(live=LIVE)
        for reason in ("music_is_playing", "voice_in_background", "not_a_microphone", "wake_phrase_not_at_start"):
            heard(service, reason=reason, text=None)
        assert b.wait_command(0.05) is None

    def test_waiting_ends_when_the_recording_does(self, service):
        b = Background(service)
        b.start(live=LIVE)
        threading.Timer(0.05, service.over.set).start()
        begun = time.monotonic()
        assert b.wait_command(9) is None and time.monotonic() - begun < 3 and not b.running

    def test_the_last_words_are_not_lost(self, service):
        b = Background(service)
        b.start(live=LIVE)
        heard(service, "stop", True, None, "stop")
        b.stop()
        assert b.wait_command(1)["action"] == "stop"

    def test_old_ones_are_gone_with_the_next_recording(self, service):
        b = Background(service)
        b.start(live=LIVE)
        heard(service)
        b.stop()
        service.over.clear()
        b.start(live=LIVE)
        assert b.wait_command(0.05) is None

    def test_whether_anybody_could_say_anything(self, service):
        b = Background(service)
        assert b.no_commands() == "nothing is being recorded"
        b.start(live=LiveOptions(max_minutes=1))
        assert "without voice commands" in b.no_commands()
        b.stop()
        service.over.clear()
        b.start(live=LIVE)
        assert b.no_commands() is None

    def test_without_a_wake_phrase_nobody_can(self):
        """The Enter key takes its place at the command line. An agent has none."""
        service = Service(deaf="the wake phrase needs sherpa-onnx")
        b = Background(service)
        b.start(live=LIVE)
        assert "sherpa-onnx" in b.no_commands()
        service.over.set()

    def test_who_gave_up_waiting_takes_nothing_away(self, service):
        b = Background(service)
        b.start(live=LIVE)
        gone, got = threading.Event(), []
        first = threading.Thread(target=lambda: got.append(b.wait_command(9, gone.is_set)))
        first.start()
        time.sleep(0.05)
        gone.set()
        heard(service, "for the next one")
        first.join(3)
        assert got == [None] and b.wait_command(1)["text"] == "for the next one"

    def test_a_file_can_play_the_microphone_without_permission(self):
        """`eardaw ui --simulate`: no microphone is opened, so nobody has to allow one."""
        service = Service(allowed=False)
        b = Background(service)
        assert b.start(live=LIVE, source=object())["device"] == "Mic"
        service.over.set()
