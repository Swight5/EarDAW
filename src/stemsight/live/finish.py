"""What can only be measured once the whole recording is there: loudness, form, the sound of each track, MIDI and mix faults.

Tracks are read from the disk one at a time, because half an hour of all of them does not fit into memory comfortably.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np

from stemsight.audit.critique import critique
from stemsight.dsp.loudness import integrated_lufs, noise_floor_dbfs, true_peak_dbtp
from stemsight.engine.content import listen
from stemsight.engine.events import Clock
from stemsight.engine.naming import Namer
from stemsight.engine.offline import Analyzer
from stemsight.project.bundle import sha256_file
from stemsight.project.midi import write_midi
from stemsight.schema import CritiqueReport, Diagnostic, validate_critique, validate_scene

from .refine import Refiner
from .scene import LiveScene


class Stems(Mapping[str, np.ndarray]):
    """Track audio that is read when it is asked for."""

    def __init__(self, scene: LiveScene):
        self.scene = scene
        self.names = [t.name for t in scene.tracks() if t.stem_audio_path]

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.names:
            raise KeyError(name)
        return self.scene.audio(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


def describe(scene: LiveScene, refiner: Refiner, progress: Callable[[str, float], None] = lambda stage, fraction: None) -> CritiqueReport | None:
    """Fill in the rest and lock the project. A measurement that fails is left out and named in the diagnostics."""
    from stemsight.dsp.fx import fx_profile

    sr = scene.sr
    mix = scene.original.read(0, scene.original.frames)
    meta: dict[str, Any] = {}
    facts: dict[str, dict[str, Any]] = {}
    sections: list[Any] = []

    def attempt(what: str, work: Callable[[], None]) -> None:
        progress(what, 0)
        try:
            work()
        except Exception as e:  # the recording is safe already, so a failed extra must not take it away
            scene.note(Diagnostic(severity="warning", code="NOT_MEASURED", stage="live", message=f"{what} failed ({type(e).__name__}: {e})"))

    def loudness() -> None:
        meta.update(integrated_lufs=integrated_lufs(mix, sr), true_peak_dbtp=true_peak_dbtp(mix, sr), noise_floor_dbfs=noise_floor_dbfs(mix, sr))

    def form() -> None:
        a = Analyzer(mix, sr, refiner.options, refiner.registry)
        a.grid = scene.grid
        sections.extend(a.sections(listen(a.mono, sr), Clock(sr, a.n, scene.grid)))

    def track(name: str, namer: Namer, events: Any) -> None:
        rel = f"midi/{name}.mid"
        (scene.root / "midi").mkdir(exist_ok=True)
        if write_midi(scene.root / rel, [events], scene.grid):
            facts[name]["midi_path"] = rel
        if events.stem_audio_path:
            x = scene.audio(name)
            facts[name]["classification"] = namer.instruments(namer.tags(x, sr))
            facts[name]["fx_profile"] = fx_profile(x, sr)

    attempt("measuring loudness", loudness)
    attempt("finding sections", form)
    for t in scene.tracks():
        facts[t.name] = {}
        attempt(f"measuring {t.name}", lambda t=t: track(t.name, refiner.namer, t))  # type: ignore[misc]
    scene.original.flush()
    meta["original_sha256"] = sha256_file(scene.original.path)
    scene.finish(meta, facts, sections)
    done = scene.scene()
    validate_scene(done)
    report: list[CritiqueReport] = []

    def check() -> None:
        report.append(critique(done, mix, Stems(scene)))
        validate_critique(report[0])
        (scene.root / "critique.json").write_text(report[0].model_dump_json(indent=1) + "\n", "utf-8")

    attempt("checking the mix", check)
    return report[0] if report else None
