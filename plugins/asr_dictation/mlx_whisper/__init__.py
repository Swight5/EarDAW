"""OpenAI Whisper (MIT) through Apple's mlx-whisper (MIT), on the Mac GPU. Runs on this computer only."""

from __future__ import annotations

import math
import platform
import sys
from importlib.util import find_spec

from stemsight.models.weights import WeightError, fetch_folder, folder_files, folder_is_cached, is_offline
from stemsight.plugins import Availability, PluginUnavailable, TranscriberPlugin
from stemsight.plugins.asr import WHISPER_LANGUAGES, RawSegment, RawWord, transcribe_regions

MODEL = "whisper-large-v3-turbo-mlx"


class MlxWhisper(TranscriberPlugin):
    id = "mlx_whisper"
    version = "1.0.0"
    license = "MIT"
    weights_license = "MIT"
    languages = WHISPER_LANGUAGES
    supports_word_timestamps = True
    model_name = MODEL

    def __init__(self):
        self.folder = None

    @classmethod
    def availability(cls, ctx):
        if sys.platform != "darwin" or platform.machine() != "arm64":
            return Availability(False, "needs a Mac with Apple Silicon")
        if find_spec("mlx_whisper") is None:
            return Availability(False, "mlx-whisper is not installed; run: pip install 'stemsight[asr-mlx]'")
        if is_offline() and not folder_is_cached(MODEL, ctx.cache_dir):
            return Availability(False, f"{MODEL} is not downloaded and offline mode is on")
        return Availability(True)

    @classmethod
    def downloads(cls, ctx):
        return folder_files(MODEL)

    def open(self, ctx):
        try:
            self.folder = str(fetch_folder(MODEL, ctx.cache_dir, progress=ctx.progress))
        except WeightError as e:
            raise PluginUnavailable(str(e)) from e

    def close(self):
        self.folder = None
        module = sys.modules.get("mlx_whisper.transcribe")
        if module is not None:  # the package keeps the last model in memory
            import mlx.core as mx

            module.ModelHolder.model = module.ModelHolder.model_path = None
            mx.clear_cache()

    def _run(self, clip, language):
        import mlx_whisper

        r = mlx_whisper.transcribe(
            clip,
            path_or_hf_repo=self.folder,
            language=language,
            word_timestamps=True,
            condition_on_previous_text=False,  # one mistake must not steer the rest
            verbose=None,
        )
        out = [
            RawSegment(
                s["text"], s["start"], s["end"],
                [RawWord(w["word"], float(w["start"]), float(w["end"]), float(w["probability"])) for w in s.get("words", [])],
                math.exp(min(0.0, s["avg_logprob"])),
            )
            for s in r["segments"]
        ]  # fmt: skip
        return out, r["language"]

    def transcribe(self, audio, regions, ctx, language=None):
        return transcribe_regions(audio, regions, self._run, language)
