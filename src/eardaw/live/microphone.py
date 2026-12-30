"""The microphone, through PortAudio. Whether it may be used at all is decided before this, in `SceneService.listen`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class MicrophoneError(RuntimeError):
    pass


def _portaudio() -> Any:
    try:
        import sounddevice
    except (ImportError, OSError) as e:  # on Linux, PortAudio itself is a system package
        raise MicrophoneError(f"PortAudio is missing ({e}); on Linux, install the package libportaudio2") from e
    except Exception as e:  # its own PortAudioError, which cannot be imported when this happens: containers and servers have no sound
        raise MicrophoneError(f"there is no sound system on this computer ({e})") from e
    return sounddevice


class Microphone:
    """A source of live audio: `start` begins calling `callback`, as PortAudio does, until `stop`."""

    kind = "microphone"

    def __init__(self, device: str | int | None = None):
        self._sd = _portaudio()
        try:
            facts: Any = self._sd.query_devices(device, "input")
        except (ValueError, self._sd.PortAudioError) as e:
            raise MicrophoneError(f"no microphone: {e}") from e
        self.device, self.name = device, str(facts["name"])
        self.channels = min(2, int(facts["max_input_channels"]))
        self.sample_rate = round(float(facts["default_samplerate"]))
        if self.channels < 1:
            raise MicrophoneError(f"{self.name} cannot record")
        self._stream: Any = None
        self._stopping = False

    def start(self, callback: Callable[[Any, int, Any, Any], None], ended: Callable[[], None]) -> None:
        """`ended` is called when the device goes away by itself, such as when it is unplugged."""
        self._stopping = False
        try:
            self._stream = self._sd.InputStream(
                device=self.device, channels=self.channels, samplerate=self.sample_rate, dtype="float32",
                latency="high",  # the device then has room for late callbacks; drafts take longer than this anyway
                callback=callback, finished_callback=lambda: None if self._stopping else ended(),
            )  # fmt: skip
            self._stream.start()
        except self._sd.PortAudioError as e:
            self.stop()
            raise MicrophoneError(f"{self.name} cannot be opened: {e}") from e

    def stop(self) -> None:
        self._stopping = True
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
