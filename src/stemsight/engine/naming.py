"""Asks every installed classifier what a sound is. A broken classifier is reported once and then left out."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from stemsight.models import tagger
from stemsight.models.labels import WHO
from stemsight.plugins import AudioBuffer, ClassifierPlugin, PluginContext, PluginUnavailable
from stemsight.plugins.registry import Registry
from stemsight.schema import Diagnostic, Severity, Tag

NAMED = 0.25  # confidence needed before a sound is called by its name
_ANY_MUSIC = {"Music", "Musical instrument", *(tagger.LABELS[i] for i in tagger.VAGUE)}
_LONE_TONES = {  # what the tagger calls a single note heard on its own
    "Heart sounds, heartbeat", "Heart murmur", "Sine wave", "Harmonic", "Chirp tone", "Hum", "Mains hum",
    "Throbbing", "Beep, bleep", "Telephone", "Dial tone", "Busy signal", "Telephone dialing, DTMF",
}  # fmt: skip
_UNTELLING = {tagger.LABELS[i] for i in (*tagger.GROUPS["music"], *tagger.VAGUE)}


class Namer:
    def __init__(self, registry: Registry, ctx: PluginContext):
        self.ctx = ctx
        self.diagnostics: list[Diagnostic] = []
        self.active: list[ClassifierPlugin] = []
        self.shapes: set[str] = set()  # classifiers that describe a sound without naming it
        for entry in registry.list("classifiers"):
            cls = registry.get("classifiers", entry.id)
            try:
                ready = cls.availability(ctx)
                if not ready.ok:
                    raise PluginUnavailable(ready.reason or "not available")
                plugin = cls()
                plugin.open(ctx)
            except PluginUnavailable as e:
                self._note("info", "CLASSIFIER_UNAVAILABLE", f"{entry.id}: {e}")
                continue
            except Exception as e:  # third-party code may fail in any way
                self._note("warning", "CLASSIFIER_FAILED", f"{entry.id} crashed: {type(e).__name__}: {e}")
                continue
            self.active.append(plugin)
            if cls.describes_shape_only:
                self.shapes.add(cls.id)

    def _note(self, severity: Severity, code: str, message: str) -> None:
        self.diagnostics.append(Diagnostic(severity=severity, code=code, stage="classification", message=message))

    def __enter__(self) -> Namer:
        return self

    def __exit__(self, *_: object) -> None:
        for plugin in self.active:
            try:
                plugin.close()
            except Exception as e:
                self._note("warning", "PLUGIN_CLOSE_FAILED", f"{plugin.id}: {type(e).__name__}: {e}")

    def tags(self, clip: np.ndarray, sr: int) -> list[Tag]:
        """Labels for a (channels, frames) clip, surest first. Mere shapes such as "Impact" come last."""
        n = clip.shape[1]
        if not n or float(np.max(np.abs(clip))) < 1e-5:
            return []
        out = []
        for plugin in list(self.active):
            try:
                weight: dict[str, float] = defaultdict(float)
                for s in plugin.classify(AudioBuffer(clip, sr), self.ctx):
                    weight[s.label] += s.confidence * (s.end_sample - s.start_sample) / n
                best: dict[str, float] = defaultdict(float)
                for label, v in weight.items():
                    best[WHO.get(label, label)] = max(best[WHO.get(label, label)], v)
                found = [Tag(label=k, confidence=round(min(1.0, v), 3), source=plugin.id) for k, v in best.items()]
            except Exception as e:
                self._note("warning", "CLASSIFIER_FAILED", f"{plugin.id} crashed: {type(e).__name__}: {e}")
                self.active.remove(plugin)
                continue
            out += [t for t in found if t.confidence >= 0.05]
        return sorted(out, key=lambda t: (t.source in self.shapes, -t.confidence))

    def names(self, tags: list[Tag], in_music: bool = False) -> list[Tag]:
        """The tags that say what made the sound, rather than "Music", "Noise" or a shape.

        Amid music, a tone is far more likely a missed note than a heartbeat or a telephone.
        """
        return [t for t in self.hints(tags, in_music) if t.confidence >= NAMED and t.source not in self.shapes]

    def hints(self, tags: list[Tag], in_music: bool = False) -> list[Tag]:
        """What an unknown sound resembles, shapes included, leaving out labels that fit almost anything."""
        skip = _UNTELLING | _LONE_TONES if in_music else _UNTELLING
        return [t for t in tags if t.label not in skip]

    def instruments(self, tags: list[Tag]) -> list[Tag]:
        """The best three tags for a whole track, leaving out labels that fit any music."""
        telling = [t for t in tags if t.label not in _ANY_MUSIC and t.source not in self.shapes]
        return (telling or tags)[:3]
