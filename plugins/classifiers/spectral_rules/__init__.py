"""Names a sound by its shape, with no model. Used when the neural tagger is unsure or missing."""

from __future__ import annotations

import numpy as np

from stemsight.plugins import ClassifierPlugin, TagSpan


class SpectralRules(ClassifierPlugin):
    id = "spectral_rules"
    version = "1.0.0"
    license = "MIT"
    labels = ("Impact", "Tone", "Rumble", "Hiss", "Noise")
    describes_shape_only = True

    def classify(self, audio, ctx):
        x = audio.samples.astype(np.float64).mean(0)
        energy = np.cumsum(x**2)
        if energy[-1] < 1e-10 * len(x):
            return []
        lo, hi = np.searchsorted(energy, np.array([0.05, 0.90]) * energy[-1])
        active_sec = (hi - lo) / audio.sample_rate

        power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1 / audio.sample_rate)
        total = power.sum() + 1e-30
        centroid = float((freqs * power).sum() / total)
        peaks = np.sort(power)[::-1][: max(1, len(power) // 50)]
        tonal = float(peaks.sum() / total)  # share of energy in the strongest 2% of bins

        if active_sec < 0.2:
            label, score = "Impact", 1 - active_sec / 0.4
        elif tonal > 0.7:
            label, score = "Tone", tonal
        elif centroid < 150:
            label, score = "Rumble", 0.7
        elif centroid > 7000 and power[freqs < 2000].sum() / total < 0.05:
            label, score = "Hiss", 0.7
        else:
            label, score = "Noise", 1 - tonal
        return [TagSpan(label, float(np.clip(score, 0.05, 0.95)), 0, len(x))]
