import csv

import pytest
from symusic import Score

from stemsight.plugins.testing import ExporterContract, load_plugin, sample_analysis
from stemsight.project import save_project
from stemsight.schema import Section


class TestDawMarkers(ExporterContract):
    plugin_cls = load_plugin(__file__)

    def test_tempo_and_markers_are_where_they_were_heard(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        s = Score(str(tmp_path / "tempo-and-markers.mid"))
        assert [round(t.qpm, 2) for t in s.tempos] == [120] and s.time_signatures[0].numerator == 4
        seconds = s.to("second")
        assert [(m.text, round(m.time, 2)) for m in seconds.markers] == [("Em", 0), ("G", 2), ("D", 4), ("A", 6)]

    def test_the_chord_guide_plays_the_chords(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        (track,) = Score(str(tmp_path / "chord-guide.mid")).to("second").tracks
        first = sorted(n.pitch % 12 for n in track.notes if n.time < 1)
        assert first == [4, 4, 7, 11] and {round(n.time) for n in track.notes} == {0, 2, 4, 6}

    def test_the_cue_sheet(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        with open(tmp_path / "cues.csv", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert [r["start_sec"] for r in rows] == sorted((r["start_sec"] for r in rows), key=float)
        chord = next(r for r in rows if r["name"] == "D")
        assert chord == {"type": "chord", "name": "D", "start": "00:00:04.000", "end": "00:00:06.000", "start_sec": "4.0000", "end_sec": "6.0000", "bar": "3", "beat": "1.00", "bpm": "120.00", "track": "chords_harmony", "confidence": "0.90"}
        assert {r["type"] for r in rows} == {"chord", "sfx", "speech", "unexplained"}

    def test_what_somebody_said_is_never_a_formula(self, plugin, ctx, tmp_path):
        """A spreadsheet runs cells that begin with these signs."""
        a = sample_analysis()
        for t in a.scene.tracks:
            for i, e in enumerate(t.events):
                if e.type == "speech":
                    t.events[i] = e.model_copy(update={"text": '=HYPERLINK("http://evil.example","x")'})
        plugin.export(save_project(a, tmp_path / "p"), tmp_path / "out", ctx)
        assert "'=HYPERLINK" in (tmp_path / "out" / "cues.csv").read_text("utf-8-sig") and ",=" not in (tmp_path / "out" / "cues.csv").read_text("utf-8-sig")

    def test_sections_become_markers(self, plugin, ctx, tmp_path):
        a = sample_analysis()
        n = a.scene.meta.duration_samples
        a.scene.timeline_sections.append(Section(id="section_1", group="A", label="chorus", start_sample=n // 2, end_sample=n, start_sec=4, end_sec=8, bar_start=3, bar_end=4, confidence=0.6))
        plugin.export(save_project(a, tmp_path / "p"), tmp_path, ctx)
        assert "Chorus" in [m.text for m in Score(str(tmp_path / "tempo-and-markers.mid")).markers]

    @pytest.mark.parametrize("empty", ["beat", "everything"])
    def test_without_a_beat_there_is_still_a_cue_sheet(self, plugin, ctx, tmp_path, empty):
        a = sample_analysis()
        a.scene.beat_grid.clear()
        a.grid = None
        if empty == "everything":
            for t in a.scene.tracks:
                t.events.clear()
        names = {p.name for p in plugin.export(save_project(a, tmp_path / "p"), tmp_path, ctx)}
        assert "cues.csv" in names and ("chord-guide.mid" in names) == (empty == "beat")
