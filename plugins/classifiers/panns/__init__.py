"""Names everyday sounds with the small neural tagger that ships with StemSight."""

from __future__ import annotations

import numpy as np

from stemsight.models.labels import LABELS
from stemsight.plugins import ClassifierPlugin, TagSpan

TOP, FLOOR = 5, 0.1


class Panns(ClassifierPlugin):
    id = "panns"
    version = "1.0.0"
    license = "MIT AND CC-BY-4.0"
    labels = LABELS

    def classify(self, audio, ctx):
        from stemsight.models import tagger

        n = audio.samples.shape[1]
        starts, scores = tagger.scores(audio.samples.mean(0), audio.sample_rate)
        spans = []
        for start, row in zip(starts, scores, strict=True):
            a = int(start * audio.sample_rate)
            b = min(n, a + int(10 * audio.sample_rate)) if len(starts) > 1 else n
            for i in np.argsort(-row)[:TOP]:
                if row[i] >= FLOOR:
                    spans.append(TagSpan(LABELS[i], round(float(row[i]), 3), a, b))
        return spans
