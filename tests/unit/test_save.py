import json

import numpy as np
import pytest
from symusic import Score

from stemsight.audit.critique import critique
from stemsight.dsp.rhythm import grid_of
from stemsight.plugins.testing import sample_analysis
from stemsight.project import BundleError, ProjectReader, save_project
from stemsight.schema import check_contract


@pytest.fixture(scope="module")
def analysis():
    return sample_analysis()


@pytest.fixture(scope="module")
def project(analysis, tmp_path_factory):
    report = critique(analysis.scene, analysis.mix, analysis.audio)
    return save_project(analysis, tmp_path_factory.mktemp("p") / "song.stemsight", critique=report)


def test_everything_can_be_read_back(analysis, project):
    r = ProjectReader(project.root)
    assert r.verify() == []
    np.testing.assert_array_equal(r.original().samples, analysis.mix)
    for name, x in analysis.audio.items():
        np.testing.assert_array_equal(r.audio(name).samples, x)
    assert r.critique is not None and r.critique.revision_id == r.scene.meta.revision_id == 1
    assert [e.id for t in r.scene.tracks for e in t.events] == [e.id for t in analysis.scene.tracks for e in t.events]


def test_tracks_with_notes_or_hits_get_a_midi_file(project):
    paths = {t.name: t.midi_path for t in project.scene.tracks}
    assert {k for k, v in paths.items() if v} == {"drums", "bass", "chords_harmony", "vocals"}
    assert len(Score(project.file(paths["bass"])).tracks[0].notes) == 16
    assert {str(p.relative_to(project.root)) for p in (project.root / "midi").iterdir()} == {v for v in paths.values() if v}


def test_the_first_revision_says_what_was_added(project):
    (diff,) = project.revisions()
    check_contract("revision", diff)
    assert (diff["from_revision"], diff["to_revision"]) == (0, 1)
    added = {c["target_id"]: c["after"] for c in diff["changes"] if c["op"] == "add"}
    assert set(added) == {t.name for t in project.scene.tracks}
    assert added["bass"]["events"] == {"note": 16} and added["chords_harmony"]["events"] == {"chord": 4, "note": 12}
    assert diff["changes"][-1]["op"] == "lock"


def test_saving_does_not_change_the_analysis(analysis, project):
    assert analysis.scene.meta.original_sha256 is None and all(t.midi_path is None for t in analysis.scene.tracks)


def test_an_existing_folder_is_never_overwritten_by_accident(analysis, project, tmp_path):
    before = json.loads((project.root / "scene.json").read_text())
    with pytest.raises(BundleError, match="already exists"):
        save_project(analysis, project.root)
    assert json.loads((project.root / "scene.json").read_text()) == before
    (tmp_path / "photos").mkdir()
    with pytest.raises(BundleError, match="not a StemSight project"):
        save_project(analysis, tmp_path / "photos", overwrite=True)


def test_the_beat_grid_survives_saving(analysis, project):
    grid = grid_of(project.scene)
    for sample in range(0, analysis.mix.shape[1], 1777):
        a, b = analysis.grid.position(sample), grid.position(sample)
        assert (a.bar, a.beat) == (b.bar, b.beat) and a.grid_offset_ms == pytest.approx(b.grid_offset_ms, abs=0.1)
    assert grid.time_signature == analysis.grid.time_signature


def test_a_scene_without_beats_has_no_grid(analysis):
    assert grid_of(analysis.scene.model_copy(update={"beat_grid": []})) is None
