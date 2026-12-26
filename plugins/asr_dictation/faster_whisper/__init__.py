"""OpenAI Whisper (MIT) through faster-whisper (MIT). Runs on this computer only."""

from __future__ import annotations

import logging
import math
from importlib.util import find_spec

from stemsight.models.weights import WeightError, fetch_folder, folder_files, folder_is_cached, is_offline
from stemsight.plugins import Availability, PluginUnavailable, TranscriberPlugin
from stemsight.plugins.asr import WHISPER_LANGUAGES, RawSegment, RawWord, transcribe_regions

MODELS = {"fast": "whisper-base-ct2", "deep": "whisper-large-v3-turbo-ct2"}


def model_for(ctx) -> str:
    name = str(ctx.config.get("asr_model") or MODELS.get(str(ctx.config.get("quality")), MODELS["deep"]))
    if name not in MODELS.values():
        raise PluginUnavailable(f"there is no speech model {name!r}; choose from {', '.join(MODELS.values())}")
    return name


class FasterWhisper(TranscriberPlugin):
    id = "faster_whisper"
    version = "1.0.0"
    license = "MIT"
    weights_license = "MIT"
    languages = WHISPER_LANGUAGES
    supports_word_timestamps = True

    def __init__(self):
        self.model = None
        self.model_name = ""

    @classmethod
    def availability(cls, ctx):
        if find_spec("faster_whisper") is None:
            return Availability(False, "faster-whisper is not installed; run: pip install 'stemsight[asr]'")
        if is_offline() and not folder_is_cached(model_for(ctx), ctx.cache_dir):
            return Availability(False, f"{model_for(ctx)} is not downloaded and offline mode is on")
        return Availability(True)

    @classmethod
    def downloads(cls, ctx):
        return folder_files(model_for(ctx))

    def open(self, ctx):
        import ctranslate2

        from faster_whisper import WhisperModel

        ctranslate2.set_log_level(logging.ERROR)  # it prints hardware tips to the terminal
        self.model_name = model_for(ctx)
        try:
            folder = fetch_folder(self.model_name, ctx.cache_dir, progress=ctx.progress)
        except WeightError as e:
            raise PluginUnavailable(str(e)) from e
        gpu = ctx.device == "cuda"
        self.model = WhisperModel(str(folder), device="cuda" if gpu else "cpu", compute_type="float16" if gpu else "int8", local_files_only=True)

    def close(self):
        self.model = None

    def _run(self, clip, language):
        segments, info = self.model.transcribe(
            clip,
            language=language,
            word_timestamps=True,
            condition_on_previous_text=False,  # one mistake must not steer the rest
            vad_filter=False,  # StemSight already chose the regions
        )
        out = [
            RawSegment(s.text, s.start, s.end, [RawWord(w.word, w.start, w.end, w.probability) for w in s.words or []], math.exp(min(0.0, s.avg_logprob)))
            for s in segments
        ]
        return out, info.language

    def transcribe(self, audio, regions, ctx, language=None):
        return transcribe_regions(audio, regions, self._run, language)
