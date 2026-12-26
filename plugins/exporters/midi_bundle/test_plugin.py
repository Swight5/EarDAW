import pytest
from symusic import Score

from stemsight.plugins import PluginError
from stemsight.plugins.testing import ExporterContract, load_plugin


class TestPlugin(ExporterContract):
    plugin_cls = load_plugin(__file__)

    def test_one_file_with_everything_and_one_per_track(self, plugin, ctx, project, tmp_path):
        files = plugin.export(project, tmp_path, ctx)
        assert {str(f.relative_to(tmp_path)) for f in files} == {
            "sample-song-00000000.mid", "tracks/drums.mid", "tracks/bass.mid", "tracks/chords_harmony.mid", "tracks/vocals.mid",
        }  # fmt: skip
        whole = Score(tmp_path / "sample-song-00000000.mid").to("second")
        assert {t.name: len(t.notes) for t in whole.tracks} == {"drums": 48, "bass": 16, "chords_harmony": 12, "vocals": 5}
        assert [m.text for m in whole.markers] == ["Em", "G", "D", "A"]
        bass = Score(tmp_path / "tracks/bass.mid").to("second").tracks[0]
        truth = [e.start_sec for e in project.scene.track("bass").events if e.type == "note"]
        assert [n.start for n in sorted(bass.notes, key=lambda n: n.start)] == pytest.approx(truth, abs=0.002)

    def test_a_project_without_notes_is_explained(self, plugin, ctx, project, tmp_path):
        class Empty:
            scene = project.scene.model_copy(update={"tracks": [project.scene.track("sfx_foley"), project.scene.track("residual")]})

        with pytest.raises(PluginError, match="no notes"):
            plugin.export(Empty(), tmp_path, ctx)
