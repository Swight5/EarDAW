import numpy as np
import pytest
from symusic import Score

from stemsight.dsp.rhythm import BeatTrack, build_grid
from stemsight.project.midi import write_midi
from stemsight.schema import ChordEvent, DrumEvent, NoteEvent, PitchBend, Track, event_id

SR = 44100


def times(start, end):
    a, b = int(start * SR), int(end * SR)
    return dict(id=event_id(start, end), start_sample=a, end_sample=b, start_sec=a / SR, end_sec=b / SR, confidence=0.9, source="t")


def note(start, end, pitch, velocity=90, bends=()):
    return NoteEvent(**{**times(start, end), "id": event_id(start, end, pitch)}, midi_pitch=pitch, velocity=velocity, pitch_bends=[PitchBend(offset_sec=o, cents=c) for o, c in bends])


def grid(beats, down=0):
    beats = np.asarray(beats, float)
    return build_grid(BeatTrack(beats, beats[down::4], 1.0), int((beats[-1] + 1) * SR), SR)


def speeding_up():
    return np.cumsum(np.concatenate([[0.37], 60 / np.linspace(100, 130, 40)]))


@pytest.mark.parametrize("beats, down", [(np.arange(0.1, 20, 0.5), 0), (speeding_up(), 0), (np.arange(0.62, 20, 0.5), 3), (None, 0)])
def test_notes_keep_their_real_time(tmp_path, beats, down):
    r = np.random.default_rng(1)
    starts = np.sort(r.uniform(0, 15, 60))
    truth = [(float(s), float(s + d), int(p)) for s, d, p in zip(starts, r.uniform(0.05, 1, 60), 40 + np.arange(60) % 40, strict=True)]
    track = Track(name="melody_lead", role="melody_lead", events=[note(*t) for t in truth])
    write_midi(tmp_path / "x.mid", [track], None if beats is None else grid(beats, down))
    got = sorted((n.start, n.end, n.pitch) for n in Score(tmp_path / "x.mid").to("second").tracks[0].notes)
    for g, t in zip(got, sorted(truth), strict=True):
        assert g[2] == t[2] and g[0] == pytest.approx(t[0], abs=0.002) and g[1] == pytest.approx(t[1], abs=0.003)


def test_a_repeated_pitch_ends_the_note_before_it(tmp_path):
    write_midi(tmp_path / "x.mid", [Track(name="bass", role="bass", events=[note(1, 3, 40), note(2, 4, 40)])], None)
    got = [(round(n.start, 2), round(n.end, 2)) for n in Score(tmp_path / "x.mid").to("second").tracks[0].notes]
    assert got == [(1, 2), (2, 4)]


@pytest.mark.parametrize("beats, down", [(np.arange(0.1, 20, 0.5), 0), (np.arange(0.62, 20, 0.5), 3)])
def test_bar_lines_fall_on_the_detected_downbeats(tmp_path, beats, down):
    g = grid(beats, down)
    write_midi(tmp_path / "x.mid", [Track(name="bass", role="bass", events=[note(1, 2, 40)])], g)
    s = Score(tmp_path / "x.mid")
    main = s.time_signatures[-1]
    assert (main.numerator, main.denominator) == (4, 4)
    downbeat = float(g.beats[g.beat_numbers == 1][0])
    ticks_to_sec = [t.time for t in s.to("second").time_signatures]
    assert ticks_to_sec[-1] == pytest.approx(downbeat, abs=0.002)


def test_drums_use_the_general_midi_drum_channel(tmp_path):
    hits = [DrumEvent(**times(t, t + 0.1), drum=d, velocity=100) for t, d in ((0, "kick"), (0.5, "snare"), (1, "hihat"), (1.5, "cymbal"), (2, "tom"))]
    write_midi(tmp_path / "x.mid", [Track(name="drums", role="drums", events=hits)], None)
    (t,) = Score(tmp_path / "x.mid").tracks
    assert t.is_drum and [n.pitch for n in t.notes] == [36, 38, 42, 49, 47]


def test_bends_are_written_with_a_twelve_semitone_range(tmp_path):
    n = note(1.0, 2.0, 60, bends=[(0.0, 0), (0.5, 100), (1.0, 200)])
    write_midi(tmp_path / "x.mid", [Track(name="melody_lead", role="melody_lead", events=[n])], None)
    t = Score(tmp_path / "x.mid").to("second").tracks[0]
    values = {round(b.time, 2): b.value for b in t.pitch_bends}
    assert values[2.0] == 0 or max(values.values()) == pytest.approx(8192 * 2 / 12, rel=0.02)
    assert [(c.number, c.value) for c in t.controls][:3] == [(101, 0), (100, 0), (6, 12)]
    assert t.pitch_bends[-1].value == 0  # the next note starts in tune


def test_chords_become_markers_and_empty_tracks_are_left_out(tmp_path):
    c = ChordEvent(**times(0, 2), symbol="Em", root="E", quality="min", bass=None)
    harmony = Track(name="chords_harmony", role="chords_harmony", events=[c, note(0, 1, 52)])
    empty = Track(name="bass", role="bass")
    assert write_midi(tmp_path / "x.mid", [harmony, empty], grid(np.arange(0, 8, 0.5)))
    s = Score(tmp_path / "x.mid")
    assert [m.text for m in s.markers] == ["Em"] and [t.name for t in s.tracks] == ["chords_harmony"]
    assert not write_midi(tmp_path / "y.mid", [empty], None) and not (tmp_path / "y.mid").exists()
