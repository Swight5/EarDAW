"""Moonshine tiny (MIT) through sherpa-onnx (Apache-2.0). Fast enough to hear a phrase again and again while it is being said."""

from importlib.util import find_spec

import numpy as np

from stemsight.models.weights import WeightError, fetch_folder, folder_files, folder_is_cached, is_offline
from stemsight.plugins import Availability, PluginUnavailable, TranscriberPlugin, TranscriptSegment, WordSpan
from stemsight.plugins.asr import RATE, RawSegment, estimated_words, transcribe_regions

MODEL = "moonshine-tiny-en"
SURE = 0.5  # the model gives no confidence of its own


class Moonshine(TranscriberPlugin):
    id = "moonshine"
    version = "1.0.0"
    license = "MIT"
    weights_license = "MIT"
    languages = ("en",)
    supports_streaming = True
    model_name = MODEL

    def __init__(self):
        self.model = None

    @classmethod
    def availability(cls, ctx):
        if find_spec("sherpa_onnx") is None:
            return Availability(False, "sherpa-onnx is not installed; run: pip install 'stemsight[live]'")
        if is_offline() and not folder_is_cached(MODEL, ctx.cache_dir):
            return Availability(False, f"{MODEL} is not downloaded and offline mode is on")
        return Availability(True)

    @classmethod
    def downloads(cls, ctx):
        return folder_files(MODEL)

    def open(self, ctx):
        import sherpa_onnx

        try:
            folder = fetch_folder(MODEL, ctx.cache_dir, progress=ctx.progress)
        except WeightError as e:
            raise PluginUnavailable(str(e)) from e
        self.model = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(folder / "encoder_model.ort"), decoder=str(folder / "decoder_model_merged.ort"), tokens=str(folder / "tokens.txt"), num_threads=1
        )

    def close(self):
        self.model = None

    def hear(self, clip):
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, clip)
        self.model.decode_stream(stream)
        return stream.result.text.strip()

    def _run(self, clip, language):
        text = self.hear(clip)
        words = estimated_words(text, clip)
        return ([RawSegment(text, 0.0, len(clip) / RATE, words, SURE)] if text else []), "en"

    def transcribe(self, audio, regions, ctx, language=None):
        found = [s for r in regions for s in transcribe_regions(audio, [r], self._run, "en")]
        return [TranscriptSegment(s.text, s.start_sample, s.end_sample, [_estimated(w) for w in s.words], s.confidence, "en") for s in found]

    def open_stream(self, ctx, language=None):
        if language not in (None, "en"):
            raise PluginUnavailable(f"{self.id} only understands English")
        return _Stream(self)


def _estimated(w):
    return type(w)(w.text, w.start_sample, w.end_sample, w.confidence, "estimated")


class _Stream:
    """One phrase. sherpa-onnx has no recognizer of this model that keeps its state, so each look hears the whole phrase again."""

    def __init__(self, plugin):
        self.plugin = plugin
        self.audio = np.zeros(0, np.float32)

    def _look(self, final):
        text = self.plugin.hear(self.audio)
        if not text:
            return []
        words = [WordSpan(w.text, round(w.start * RATE), round(w.end * RATE), w.probability, "estimated") for w in estimated_words(text, self.audio)]
        return [TranscriptSegment(text, words[0].start_sample, words[-1].end_sample, words, SURE, "en", is_final=final)]

    def accept(self, audio):
        self.audio = np.concatenate([self.audio, audio.samples.mean(0)])
        return self._look(False)

    def finish(self):
        return self._look(True)

    def close(self):
        self.audio = np.zeros(0, np.float32)
