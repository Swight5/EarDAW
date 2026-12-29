"""Every stem as WAV and every part as MIDI, all beginning at zero, with a manifest that says what belongs together."""

import json

import numpy as np

from stemsight.audit.residual import TOLERANCE
from stemsight.dsp.grid import grid_of
from stemsight.plugins import ExporterPlugin
from stemsight.project.bundle import sha256_file
from stemsight.project.midi import write_midi
from stemsight.render.stream import BLOCK, WavView


class StemsMidi(ExporterPlugin):
    id = "stems_midi"
    version = "1.0.0"
    license = "MIT"
    format_name = "Stems and MIDI"

    def export(self, project, dest, ctx):
        scene, grid = project.scene, grid_of(project.scene)
        files = []

        def add(path, kind, track):
            files.append({"path": path.relative_to(dest).as_posix(), "kind": kind, "track": track and track.name, "role": track and track.role, "bytes": path.stat().st_size, "sha256": sha256_file(path)})

        (dest / "stems").mkdir(parents=True, exist_ok=True)
        stems = [t for t in scene.tracks if t.stem_audio_path or project.is_live]
        for t in stems:
            view, path = WavView(project, t.name), dest / "stems" / f"{t.name}.wav"
            with open(path, "wb") as out:
                out.writelines(view.blocks(0, view.size))
            add(path, "stem", t)
        for name, tracks in ((scene.project_id, scene.tracks), *((t.name, [t]) for t in scene.tracks)):
            path = dest / "midi" / f"{name}.mid"
            if write_midi(path, tracks, grid):
                add(path, "midi", None if len(tracks) > 1 or name == scene.project_id else tracks[0])

        meta = scene.meta
        manifest = {
            "made_by": "StemSight stems_midi", "project_id": scene.project_id, "revision_id": meta.revision_id, "status": meta.refinement_status,
            "sample_rate": meta.sample_rate, "duration_samples": meta.duration_samples, "duration_sec": meta.duration_sec,
            "bpm": meta.bpm, "time_signature": meta.time_signature and f"{meta.time_signature.numerator}/{meta.time_signature.denominator}",
            "key": meta.key and f"{meta.key.tonic} {meta.key.mode}",
            "aligned": "every file begins at 0:00.000 of the recording",
            "null_test": self.null_test(project, stems), "files": files,
        }  # fmt: skip
        path = dest / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
        return [*(dest / f["path"] for f in files), path]

    @staticmethod
    def null_test(project, stems):
        """All stems, the residual included, against the original."""
        worst, loudest = 0.0, 1.0
        for a in range(0, project.scene.meta.duration_samples, BLOCK):
            mix = project.part(None, a, a + BLOCK).astype(np.float64)
            error = sum(project.part(t.name, a, a + BLOCK).astype(np.float64) for t in stems) - mix
            worst, loudest = max(worst, float(np.abs(error).max())), max(loudest, float(np.abs(mix).max()))
        return {"tracks": len(stems), "largest_error": worst, "tolerance": TOLERANCE * loudest, "passed": worst <= TOLERANCE * loudest}
