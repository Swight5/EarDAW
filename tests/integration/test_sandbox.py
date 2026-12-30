"""With folders set, the service itself keeps to them, so no front end can forget to."""

import numpy as np
import pytest
import soundfile as sf

from eardaw.engine.offline import Options
from eardaw.folders import Folders, NotAllowed
from eardaw.live.simulate import Simulated
from eardaw.plugins.registry import discover
from eardaw.plugins.testing import sample_analysis
from eardaw.project import BundleError, save_project
from eardaw.service import SceneService
from tests.synth.audio import SR


@pytest.fixture
def place(tmp_path):
    for name in ("music", "private"):
        (tmp_path / name).mkdir()
        save_project(sample_analysis(), tmp_path / name / "song.eardaw")
        sf.write(tmp_path / name / "tone.wav", np.zeros((SR, 2), np.float32), SR)
    return tmp_path


@pytest.fixture
def service(place):
    return SceneService(discover(entry_points=False, user_dir=None), folders=Folders.of([place / "music"]))


FAST = Options(speech=False)


def test_analysing_a_file_outside(service, place):
    with pytest.raises(NotAllowed):
        service.analyze(place / "private" / "tone.wav", place / "music" / "x.eardaw", FAST)


def test_analysing_into_a_folder_outside(service, place):
    with pytest.raises(NotAllowed):
        service.analyze(place / "music" / "tone.wav", place / "private" / "x.eardaw", FAST)
    assert not (place / "private" / "x.eardaw").exists()


def test_a_new_project_goes_next_to_its_source(service, place, monkeypatch):
    monkeypatch.chdir(place / "private")
    project = service.analyze("tone.wav", options=FAST)
    assert project.root == (place / "music" / "tone.eardaw").resolve()


def test_recording_into_a_folder_outside(service, place):
    source = Simulated(np.zeros((2, SR), np.float32), SR)
    with pytest.raises(NotAllowed):
        service.listen(place / "private" / "x.eardaw", FAST, source=source)
    assert service.session is None


def test_opening_a_project_outside(service, place):
    with pytest.raises(NotAllowed):
        service.open(place / "private" / "song.eardaw")
    assert service.open("song.eardaw").scene.project_id == "sample-song-00000000"


def test_exporting(service, place):
    project = service.open("song.eardaw")
    for dest in (place / "private" / "midi", project.root / "stems", project.root):
        with pytest.raises(NotAllowed):
            service.export(project, "midi_bundle", dest)
    assert service.export(project, "midi_bundle", place / "music" / "midi")


def test_a_project_opened_elsewhere_is_refused_too(service, place):
    with pytest.raises(NotAllowed):
        service.export(SceneService(service.registry).open(place / "private" / "song.eardaw"), "midi_bundle", place / "music" / "midi")


def test_finding_a_project_by_its_id(service, place):
    assert service.project("sample-song-00000000").root == (place / "music" / "song.eardaw").resolve()
    assert service.project().root == (place / "music" / "song.eardaw").resolve()
    with pytest.raises(BundleError, match="sample-song-00000000"):
        service.project("another-song")


def test_no_project_yet(tmp_path):
    with pytest.raises(BundleError, match="no project yet"):
        SceneService(folders=Folders.of([tmp_path])).project()


def test_a_person_at_the_command_line_is_not_limited(place):
    assert SceneService().open(place / "private" / "song.eardaw").scene


def test_a_track_of_a_project_becomes_a_project_beside_it(service, place):
    solo = service.reassemble(service.open("song.eardaw"), solo=["bass"], output="song.eardaw/renders/bass.wav")
    project = service.analyze(solo.path, options=FAST)
    assert project.root == (place / "music" / "song-bass.eardaw").resolve()
    assert service.project(project.scene.project_id).root == project.root
    again = service.analyze(solo.path, options=FAST, overwrite=True)
    assert again.root == project.root and solo.path.exists()
