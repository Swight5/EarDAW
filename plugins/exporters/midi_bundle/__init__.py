"""Exports notes, drum hits and chord names as MIDI. The tempo map follows the detected beats."""

from stemsight.dsp.rhythm import grid_of
from stemsight.plugins import ExporterPlugin, PluginError
from stemsight.project.midi import write_midi


class MidiBundle(ExporterPlugin):
    id = "midi_bundle"
    version = "1.0.0"
    license = "MIT"
    format_name = "MIDI"

    def export(self, project, dest, ctx):
        scene, grid = project.scene, grid_of(project.scene)
        whole = dest / f"{scene.project_id}.mid"
        if not write_midi(whole, scene.tracks, grid):
            raise PluginError("this project has no notes or drum hits to export")
        files = [whole]
        for track in scene.tracks:
            path = dest / "tracks" / f"{track.name}.mid"
            if write_midi(path, [track], grid):
                files.append(path)
        return files
