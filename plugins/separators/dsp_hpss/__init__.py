"""Model-free separation. Steady sounds and sudden sounds pull apart with median filters (Fitzgerald 2010).

A kick drum defeats the usual filters: it is too long to look sudden and too narrow to look broadband. Below
250 Hz, "steady" therefore means a level that holds for at least 150 ms, and "sudden" is whatever sticks out above it.

Every sound goes to some stem, so nothing is left in the residual. What no event explains there is reported by the
coverage check instead.
"""

from __future__ import annotations

import numpy as np

from stemsight.plugins import AudioBuffer, SeparatorPlugin

N_FFT, HOP = 4096, 512
ACROSS_TIME, ACROSS_PITCH = 17, 31  # median lengths, in frames and bins
LOW_HZ = 250.0
HOLD_SEC = 0.15
BASS_HZ = (120.0, 170.0)  # crossover between bass and everything else


class DspHpss(SeparatorPlugin):
    id = "dsp_hpss"
    version = "1.0.0"
    license = "MIT"
    method = "dsp"
    stem_roles = {"drums": "drums", "bass": "bass", "other": "chords_harmony"}

    def separate(self, mix, ctx):
        import librosa
        from scipy.ndimage import grey_opening, median_filter

        from stemsight.dsp.blocks import process_blocks

        sr, n = mix.sample_rate, mix.samples.shape[1]
        freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
        low = np.clip((BASS_HZ[1] - freqs) / (BASS_HZ[1] - BASS_HZ[0]), 0, 1)[:, None].astype(np.float32)

        def split(chunk, _start):
            m = chunk.shape[-1]
            padded = np.pad(chunk, ((0, 0), (0, max(0, N_FFT - m))))
            spec = librosa.stft(padded, n_fft=N_FFT, hop_length=HOP)
            level = np.abs(spec).mean(0)
            cut = N_FFT // 2 // HOP  # a recording that stops in mid-note must not end in a drum hit
            if level.shape[1] > 2 * cut:
                level[:, -cut:] = level[:, -cut - 1 : -cut]
            flat, spiky = median_filter(level, (1, ACROSS_TIME)), median_filter(level, (ACROSS_PITCH, 1))
            deep = freqs < LOW_HZ
            flat[deep] = grey_opening(level[deep], (1, max(3, round(HOLD_SEC * sr / HOP))), mode="nearest")
            spiky[deep] = np.maximum(level[deep] - flat[deep], 0)
            steady = np.empty_like(level)
            steady[deep] = librosa.util.softmask(flat[deep], spiky[deep], power=4)
            steady[~deep] = librosa.util.softmask(flat[~deep], spiky[~deep], power=2)
            sudden = 1 - steady
            masks = {"drums": sudden, "bass": steady * low, "other": steady * (1 - low)}
            return {k: librosa.istft(spec * w, hop_length=HOP, n_fft=N_FFT, length=padded.shape[-1])[..., :m] for k, w in masks.items()}

        scale = float(ctx.config.get("segment_scale", 1.0))
        stems = process_blocks(mix.samples, split, int(45 * scale * sr), sr // 2)
        ctx.progress(1.0)
        return {k: AudioBuffer(v[:, :n].astype(np.float32), sr) for k, v in stems.items()}
