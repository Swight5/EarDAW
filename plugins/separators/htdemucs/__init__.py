"""HTDemucs v4 through the maintained `demucs` package. Weights download once and are hash-checked."""

from __future__ import annotations

from fractions import Fraction
from importlib.util import find_spec

import numpy as np

from stemsight.models.weights import MANIFEST, WeightError, fetch, is_cached, is_offline
from stemsight.plugins import AudioBuffer, Availability, PluginUnavailable, ResourceExhausted, SeparatorPlugin

WEIGHTS = "htdemucs.safetensors"
RATE = 44100
NO_MEMORY = ("out of memory", "can't allocate memory", "not enough memory", "invalid buffer size")  # GPU, macOS/Linux, Windows, Metal


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))


def _resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    import soxr

    return x if a == b else soxr.resample(x.T, a, b, quality="VHQ").T


class HTDemucs(SeparatorPlugin):
    id = "htdemucs"
    version = "1.0.0"
    license = "MIT"
    stem_roles = {"drums": "drums", "bass": "bass", "other": "chords_harmony", "vocals": "vocals"}
    weights = (WEIGHTS,)

    def __init__(self):
        self.model = None
        self.segment = Fraction()

    @classmethod
    def availability(cls, ctx):
        for package in ("torch", "demucs"):
            if find_spec(package) is None:
                return Availability(False, f"{package} is not installed; run: pip install 'stemsight[deep]'")
        if is_offline() and not is_cached(MANIFEST[WEIGHTS], ctx.cache_dir):
            return Availability(False, "HTDemucs weights are not downloaded and offline mode is on")
        return Availability(True)

    @classmethod
    def downloads(cls, ctx):
        return [MANIFEST[WEIGHTS]]

    def open(self, ctx):
        from demucs.hf import load_safetensors_model

        try:
            path = fetch(WEIGHTS, ctx.cache_dir)
        except WeightError as e:
            raise PluginUnavailable(str(e)) from e
        self.model = load_safetensors_model(path).eval()
        self.segment = Fraction(self.model.segment)

    def close(self):
        if self.model is not None:
            import torch

            self.model = None
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def _pair(self, x: np.ndarray, ctx) -> dict[str, np.ndarray]:
        import torch
        from demucs.apply import apply_model

        # The network pads whatever it gets to its own segment length, so only changing that length saves memory.
        self.model.segment = self.segment * Fraction(str(ctx.config.get("segment_scale", 1)))
        ref = x.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) + 1e-8
        try:
            with torch.inference_mode():
                y = apply_model(
                    self.model,
                    torch.from_numpy(((x - mean) / std).astype(np.float32))[None],
                    shifts=0,  # random shifts would make results differ between runs
                    split=True,
                    overlap=0.25,
                    device=ctx.device,
                )[0]
        except RuntimeError as e:
            if any(words in str(e).lower() for words in NO_MEMORY):
                raise ResourceExhausted(str(e)) from e
            raise
        return dict(zip(self.model.sources, y.cpu().numpy() * std, strict=True))

    def separate(self, mix, ctx):
        x, sr, n = mix.samples, mix.sample_rate, mix.samples.shape[1]
        y = _resample(x, sr, RATE)
        out = {name: np.zeros(x.shape, np.float32) for name in self.stem_roles}
        for c in range(0, x.shape[0], 2):  # the model takes stereo; mono is doubled, surround goes pair by pair
            pair = y[c : c + 2]
            single = pair.shape[0] == 1
            stems = self._pair(np.repeat(pair, 2, 0) if single else pair, ctx)
            for name, s in stems.items():
                s = _fit(_resample(s, RATE, sr), n)
                out[name][c : c + 2] = s.mean(0, keepdims=True) if single else s
            ctx.progress(min(1.0, (c + 2) / x.shape[0]))
        return {k: AudioBuffer(v, sr) for k, v in out.items()}
