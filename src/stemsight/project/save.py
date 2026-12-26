"""Turns a finished analysis into a project folder."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from stemsight.engine.offline import Analysis
from stemsight.schema import CritiqueReport, Scene

from .bundle import ProjectReader, ProjectWriter
from .midi import write_midi


def first_revision(scene: Scene) -> dict[str, object]:
    """What the analysis put into a project that was empty before."""

    def change(op: str, path: str, target: str | None, after: dict[str, object], reason: str) -> dict[str, object]:
        return {"op": op, "path": path, "target_id": target, "before": None, "after": after, "reason": reason}

    added = [
        change("add", f"/tracks/{i}", t.name, {"stem_method": t.stem_method, "events": dict(sorted(Counter(e.type for e in t.events).items()))}, "analyzed")
        for i, t in enumerate(scene.tracks)
    ]
    return {
        "from_revision": 0,
        "to_revision": scene.meta.revision_id,
        "created_at": scene.meta.created_at,
        "refinement_status": scene.meta.refinement_status,
        "changes": [*added, change("lock", "/", None, {"locked_until_sample": scene.meta.locked_until_sample}, "analysis_finished")],
    }


def save_project(analysis: Analysis, target: str | Path, overwrite: bool = False, critique: CritiqueReport | None = None) -> ProjectReader:
    """Write the original, every stem, MIDI and the scene to `target`. Nothing appears there until all of it is valid."""
    scene, sr = analysis.scene, analysis.sample_rate
    with ProjectWriter(target, overwrite) as w:
        sha = w.write_audio(scene.meta.original_audio_path, analysis.mix, sr)
        tracks = []
        for t in scene.tracks:
            if t.stem_audio_path:
                w.write_audio(t.stem_audio_path, analysis.audio[t.name], sr)
            midi = f"midi/{t.name}.mid"
            written = write_midi(w.path(midi), [t], analysis.grid)
            tracks.append(t.model_copy(update={"midi_path": midi if written else None}))
        meta = scene.meta.model_copy(update={"original_sha256": sha})
        scene = scene.model_copy(update={"meta": meta, "tracks": tracks})
        w.append_revision(first_revision(scene))
        w.publish(scene, critique)
    return ProjectReader(target)
