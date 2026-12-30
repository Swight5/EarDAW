"""The thin layer over PortAudio, with a stand-in for the device. No test ever opens a real microphone."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from eardaw.live import microphone
from eardaw.live.microphone import Microphone, MicrophoneError


class Stream:
    made = []

    def __init__(self, **options):
        self.options, self.running, self.closed = options, False, False
        Stream.made.append(self)

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def close(self):
        self.closed = True


class PortAudioError(Exception):
    pass


@pytest.fixture
def device(monkeypatch):
    Stream.made = []
    facts = {"name": "Built-in", "max_input_channels": 1, "default_samplerate": 48000.0}
    fake = SimpleNamespace(InputStream=Stream, PortAudioError=PortAudioError, query_devices=lambda device=None, kind=None: facts)
    monkeypatch.setattr(microphone, "_portaudio", lambda: fake)
    return SimpleNamespace(facts=facts, module=fake)


def test_records_floats_at_the_devices_own_rate(device):
    mic = Microphone()
    assert (mic.name, mic.sample_rate, mic.channels) == ("Built-in", 48000, 1)
    calls = []
    mic.start(lambda *a: calls.append(a), lambda: None)
    (s,) = Stream.made
    assert s.running and s.options["dtype"] == "float32" and s.options["latency"] == "high"
    s.options["callback"](np.zeros((4, 1)), 4, None, None)
    assert len(calls) == 1
    mic.stop()
    assert s.closed


def test_takes_two_channels_at_most(device):
    device.facts["max_input_channels"] = 8
    assert Microphone().channels == 2


def test_says_when_the_device_goes_away_but_not_when_we_stop_it(device):
    gone, mic = [], Microphone()
    mic.start(lambda *a: None, lambda: gone.append(1))
    Stream.made[0].options["finished_callback"]()
    assert gone == [1]
    mic.stop()
    Stream.made[0].options["finished_callback"]()
    assert gone == [1]


def test_problems_come_as_one_clear_line(device):
    def missing(device=None, kind=None):
        raise ValueError("No input device matching 'x'")

    device.module.query_devices = missing
    with pytest.raises(MicrophoneError, match="No input device"):
        Microphone("x")

    device.module.query_devices = lambda device=None, kind=None: {**device_facts, "max_input_channels": 0}
    device_facts = device.facts
    with pytest.raises(MicrophoneError, match="cannot record"):
        Microphone()


def test_a_device_that_will_not_open(device, monkeypatch):
    def refuse(**_):
        raise PortAudioError("Device unavailable [PaErrorCode -9985]")

    mic = Microphone()
    monkeypatch.setattr(device.module, "InputStream", refuse)
    with pytest.raises(MicrophoneError, match="unavailable"):
        mic.start(lambda *a: None, lambda: None)
    mic.stop()


def test_a_computer_without_a_sound_system(tmp_path, monkeypatch):
    """Containers and servers: PortAudio is installed, but it raises an error of its own while it is imported."""
    (tmp_path / "sounddevice.py").write_text("class PortAudioError(Exception): pass\nraise PortAudioError(\"PulseAudio_Initialize: Can't connect to server\")\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    with pytest.raises(MicrophoneError, match="no sound system.*PulseAudio"):
        Microphone()
