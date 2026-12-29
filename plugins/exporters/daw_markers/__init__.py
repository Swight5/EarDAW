"""The tempo map, sections and chords of a recording as MIDI markers, and everything that happens in it as a cue sheet."""

import csv

from stemsight.dsp.grid import grid_of
from stemsight.plugins import ExporterPlugin
from stemsight.project.midi import write_chord_guide, write_markers
from stemsight.schema import ChordEvent, SfxEvent, SpeechEvent, UnclassifiedEvent
from stemsight.views.untrusted import plain

COLUMNS = ("type", "name", "start", "end", "start_sec", "end_sec", "bar", "beat", "bpm", "track", "confidence")


def timecode(sec):
    ms = round(sec * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def harmless(text):
    """A spreadsheet takes a cell that begins with one of these signs for a formula and runs it."""
    text = plain(text, 300)
    return f"'{text}" if text[:1] in "=+-@" and text else text


class DawMarkers(ExporterPlugin):
    id = "daw_markers"
    version = "1.0.0"
    license = "MIT"
    format_name = "Tempo, markers and cue sheet"

    def export(self, project, dest, ctx):
        scene, grid = project.scene, grid_of(project.scene)
        dest.mkdir(parents=True, exist_ok=True)
        files = []
        for name, write in (("tempo-and-markers.mid", write_markers), ("chord-guide.mid", write_chord_guide)):
            if write(dest / name, scene, grid):
                files.append(dest / name)

        def row(kind, name, start, end, track, confidence):
            at = grid.position(round(start * scene.meta.sample_rate)) if grid else None
            bpm = f"{grid.tempo_at(start):.2f}" if grid else ""
            return (kind, harmless(name), timecode(start), timecode(end), f"{start:.4f}", f"{end:.4f}", at.bar if at else "", f"{at.beat:.2f}" if at else "", bpm, track, f"{confidence:.2f}")

        rows = [(s.start_sec, row("section", s.label.replace("_", " "), s.start_sec, s.end_sec, "", s.confidence)) for s in scene.timeline_sections]
        for t in scene.tracks:
            for e in t.events:
                named = {
                    ChordEvent: lambda e: ("chord", e.symbol), SfxEvent: lambda e: ("sfx", e.tags[0].label),
                    SpeechEvent: lambda e: ("speech", e.text), UnclassifiedEvent: lambda e: ("unexplained", f"{e.level_dbfs:.0f} dBFS around {e.spectral_centroid_hz:.0f} Hz"),
                }.get(type(e))  # fmt: skip
                if named:
                    rows.append((e.start_sec, row(*named(e), e.start_sec, e.end_sec, t.name, e.confidence)))
        path = dest / "cues.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # the mark at the start tells Excel that this is UTF-8
            out = csv.writer(f)
            out.writerow(COLUMNS)
            out.writerows(r for _, r in sorted(rows, key=lambda r: r[0]))
        return [*files, path]
