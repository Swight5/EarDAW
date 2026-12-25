"""Model-free separation. Steady sounds and sudden sounds pull apart with median filters (Fitzgerald 2010)."""

from __future__ import annotations

import librosa
import numpy as np

from stemsight.dsp.blocks import process_blocks
from stemsight.plugins import AudioBuffer, SeparatorPlugin

N_FFT, HOP = 2048, 512
BASS_HZ = (120.0, 170.0)  # crossover between bass and everything else
MARGIN = 1.5  # above 1, sound that is neither steady nor sudden stays in the residual


class DspHpss(SeparatorPlugin):
    id = "dsp_hpss"
    version = "1.0.0"
    license = "MIT"
    method = "dsp"
    stem_roles = {"drums": "drums", "bass": "bass", "other": "chords_harmony"}

    def separate(self, mix, ctx):
        sr, n = mix.sample_rate, mix.samples.shape[1]
        freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
        low = np.clip((BASS_HZ[1] - freqs) / (BASS_HZ[1] - BASS_HZ[0]), 0, 1)[:, None].astype(np.float32)

        def split(chunk, _start):
            m = chunk.shape[-1]
            padded = np.pad(chunk, ((0, 0), (0, max(0, N_FFT - m))))
            spec = librosa.stft(padded, n_fft=N_FFT, hop_length=HOP)
            steady, sudden = librosa.decompose.hpss(np.abs(spec).mean(0), mask=True, margin=MARGIN)
            masks = {"drums": sudden, "bass": steady * low, "other": steady * (1 - low)}
            return {k: librosa.istft(spec * w, hop_length=HOP, n_fft=N_FFT, length=padded.shape[-1])[..., :m] for k, w in masks.items()}

        scale = float(ctx.config.get("segment_scale", 1.0))
        stems = process_blocks(mix.samples, split, int(45 * scale * sr), sr // 2)
        ctx.progress(1.0)
        return {k: AudioBuffer(v[:, :n].astype(np.float32), sr) for k, v in stems.items()}
