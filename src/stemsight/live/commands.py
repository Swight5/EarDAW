"""Voice commands. Everything the microphone picks up is untrusted: a video, a song or a visitor can say anything at all.

A phrase therefore only counts as a command when all of this holds:

1. The user turned voice commands on, and the sound comes from the microphone rather than a file.
2. The wake phrase came right at the start, or the user pressed Enter just before. The wake phrase is found by its own small
   network in the sound; reading it in a transcript is not enough.
3. No music is playing, and the voice stands clearly above the background.
4. It is one of the few harmless actions listed here. Other requests are handed on as text, marked as untrusted.

This cannot tell the user's voice from another clear voice nearby, such as a television without music, so no action here may
ever do more than stop or mark a recording.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import numpy as np

from stemsight.models.weights import MANIFEST, WeightError, fetch, unpacked
from stemsight.plugins import PluginUnavailable
from stemsight.schema import SpeechEvent

ARMED_SEC = 6.0  # how long the Enter key or a wake phrase by itself keeps the gate open
START_SEC = 2.2  # a wake phrase is found up to this long after its phrase began
MUSIC, CLEAR_DB = 0.1, 10.0
Action = Literal["stop", "mark"]
_ACTIONS: dict[Action, re.Pattern[str]] = {
    "stop": re.compile(r"(please )?stop( (listening|recording))?( now)?( please)?"),
    "mark": re.compile(r"(please )?mark( (this|that|here))?( (moment|spot|point|place))?( please)?"),
}


@dataclass(frozen=True, slots=True)
class Command:
    accepted: bool
    at_sec: float
    by: Literal["wake_phrase", "key"]
    action: Action | None = None
    reason: str | None = None  # why it was not accepted
    text: str | None = None  # only for a request that passed every check on where it came from


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def without_wake(text: str, wake: str) -> str | None:
    """What follows the wake phrase, or None when the text does not begin with it. Recognizers spell a made-up name in many ways."""
    words, target = text.split(), _letters(wake)
    best, at = 0.0, 0
    for i in range(1, min(len(words), len(wake.split()) + 2) + 1):
        ratio = SequenceMatcher(None, _letters("".join(words[:i])), target, autojunk=False).ratio()
        if ratio >= best:
            best, at = ratio, i
    return " ".join(words[at:]) if best >= 0.6 else None


def action_of(text: str) -> Action | None:
    """The action that the whole text asks for. Extra words such as "don't" make it unknown."""
    plain = " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())
    return next((a for a, pattern in _ACTIONS.items() if pattern.fullmatch(plain)), None)


class Gate:
    def __init__(self, wake_phrase: str, kind: str):
        self.wake_phrase, self.kind = wake_phrase, kind
        self._woke: float | None = None
        self._armed: tuple[float, float, Literal["wake_phrase", "key"]] | None = None  # from, until, by

    def woke(self, at_sec: float) -> None:
        """The wake phrase was found in the sound, ending at about this time."""
        self._woke = at_sec

    def arm(self, at_sec: float, by: Literal["wake_phrase", "key"] = "key") -> None:
        self._armed = (at_sec, at_sec + ARMED_SEC, by)

    def hold(self, at_sec: float) -> None:
        """A key went down and stays down."""
        self._armed = (at_sec, float("inf"), "key")

    def release(self, at_sec: float) -> None:
        """The key came up. What began before that still counts, because phrases are understood only after they end."""
        if self._armed and self._armed[1] == float("inf"):
            self._armed = (self._armed[0], at_sec, "key")

    def judge(self, e: SpeechEvent, music: float, snr_db: float) -> Command | None:
        """Decide about a finished phrase. None means that nobody was addressing StemSight."""
        if not e.is_final:
            return None
        by: Literal["wake_phrase", "key"] | None = None
        text = e.text
        reason = None
        if self._woke is not None and e.start_sec - 0.5 <= self._woke <= e.end_sec + 1.0:
            by = "wake_phrase"
            if self._woke > e.start_sec + START_SEC:
                reason = "wake_phrase_not_at_start"
            rest = without_wake(text, self.wake_phrase)
            text = text if rest is None else rest
            self._woke = None
        elif self._armed and self._armed[0] <= e.start_sec <= self._armed[1]:
            by = self._armed[2]
        if by is None:
            return None
        self._armed = None
        if self.kind != "microphone":
            reason = "not_a_microphone"
        elif music >= MUSIC:
            reason = "music_is_playing"
        elif snr_db < CLEAR_DB:
            reason = "voice_in_background"
        if reason:
            return Command(False, e.start_sec, by, reason=reason)
        if not _letters(text):
            self.arm(e.end_sec, by)
            return Command(False, e.start_sec, by, reason="waiting_for_the_command")
        action = action_of(text)
        return Command(action is not None, e.start_sec, by, action, None if action else "unknown_command", text)


# -- the wake phrase in the sound ------------------------------------------------------------------------

WAKE_MODEL = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
_PART = "epoch-12-avg-2-chunk-16-left-64"
_FILES = ("tokens.txt", "bpe.model", f"encoder-{_PART}.int8.onnx", f"decoder-{_PART}.onnx", f"joiner-{_PART}.int8.onnx")


class WakeWord:
    """Finds a phrase in 16 kHz audio with sherpa-onnx (Apache-2.0) and a 3.3 MB network."""

    def __init__(self, phrase: str, cache: Path | None = None):
        try:
            import sentencepiece
            import sherpa_onnx
        except ImportError as e:
            raise PluginUnavailable("the wake phrase needs sherpa-onnx; run: pip install 'stemsight[live]'") from e
        try:
            folder = unpacked(fetch(MANIFEST[WAKE_MODEL], cache), _FILES)
        except WeightError as e:
            raise PluginUnavailable(str(e)) from e
        pieces: Any = sentencepiece.SentencePieceProcessor(model_file=str(folder / "bpe.model"))  # type: ignore[call-arg]
        known = {line.rsplit(" ", 1)[0] for line in (folder / "tokens.txt").read_text("utf-8").splitlines()}
        lines = []
        for spelling in dict.fromkeys((phrase.upper(), phrase.upper().replace("STEMSIGHT", "STEM SIGHT"))):
            tokens = pieces.encode(spelling, out_type=str)
            if not tokens or not set(tokens) <= known:
                raise PluginUnavailable(f"the wake phrase {phrase!r} can only have English letters and spaces")
            lines.append(" ".join(tokens))
        self._spotter = self._make(sherpa_onnx, folder, lines)
        self.begin()

    def begin(self) -> None:
        """Forget everything. Call this before each phrase: measured, what came before can hide a wake phrase completely."""
        self._stream = self._spotter.create_stream()
        self._stream.accept_waveform(16000, np.zeros(8000, np.float32))

    @staticmethod
    def _make(sherpa_onnx: Any, folder: Path, lines: list[str]) -> Any:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as f:  # the library only reads phrases from a file
            f.write("\n".join(lines) + "\n")
            f.flush()
            return sherpa_onnx.KeywordSpotter(
                tokens=str(folder / _FILES[0]), encoder=str(folder / _FILES[2]), decoder=str(folder / _FILES[3]), joiner=str(folder / _FILES[4]),
                keywords_file=f.name, num_threads=1, keywords_threshold=0.15, keywords_score=1.5,
            )  # fmt: skip

    def accept(self, y: np.ndarray) -> bool:
        """True when the phrase has just been completed."""
        self._stream.accept_waveform(16000, y)
        found = False
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            if self._spotter.get_result(self._stream):
                self._spotter.reset_stream(self._stream)
                found = True
        return found
