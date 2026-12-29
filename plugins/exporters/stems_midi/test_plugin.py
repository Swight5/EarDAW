import hashlib
import json

import numpy as np
import soundfile as sf

from stemsight.plugins.testing import ExporterContract, load_plugin


class TestStemsMidi(ExporterContract):
    plugin_cls = load_plugin(__file__)

    def test_the_stems_add_up_to_the_original(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        stems = [sf.read(p, dtype="float64")[0] for p in sorted((tmp_path / "stems").glob("*.wav"))]
        truth = project.original().samples.T
        assert len(stems) == 6 and {s.shape for s in stems} == {truth.shape}
        assert np.max(np.abs(sum(stems) - truth)) <= 2**-22

    def test_the_manifest_is_true(self, plugin, ctx, project, tmp_path):
        files = plugin.export(project, tmp_path, ctx)
        m = json.loads((tmp_path / "manifest.json").read_text())
        assert {tmp_path / f["path"] for f in m["files"]} == set(files) - {tmp_path / "manifest.json"}
        for f in m["files"]:
            raw = (tmp_path / f["path"]).read_bytes()
            assert f["sha256"] == hashlib.sha256(raw).hexdigest() and f["bytes"] == len(raw)
        assert m["null_test"]["passed"] and m["null_test"]["tracks"] == 6 and m["bpm"] == 120 and m["key"] == "E minor" and m["sample_rate"] == 22050
        assert {f["track"] for f in m["files"] if f["kind"] == "stem"} == {t.name for t in project.scene.tracks}

    def test_midi_lies_beside_the_stems_under_the_same_name(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        midi = {p.stem for p in (tmp_path / "midi").glob("*.mid")}
        assert {"bass", "drums", "vocals", "chords_harmony"} < midi and midi - {p.stem for p in (tmp_path / "stems").glob("*.wav")} == {project.scene.project_id}
