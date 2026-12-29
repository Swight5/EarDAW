"""Putting tracks back together. What is played and what is left out must add up to the recording, sample by sample."""

import numpy as np
import pytest

from stemsight import render
from stemsight.audit.residual import TOLERANCE
from stemsight.folders import Folders, NotAllowed
from stemsight.plugins.testing import sample_analysis
from stemsight.project import BundleError, read_float_wav, save_project, write_float_wav
from stemsight.service import SceneService


def tolerance(x):
    return TOLERANCE * max(1.0, float(np.max(np.abs(x))))


@pytest.fixture(scope="module")
def analysis():
    return sample_analysis()


@pytest.fixture
def home(tmp_path, analysis):
    save_project(analysis, tmp_path / "song.stemsight")
    return tmp_path.resolve()


@pytest.fixture
def service(home):
    return SceneService(folders=Folders.of([home]))


@pytest.fixture
def project(service):
    return service.project()


def test_everything_together_is_the_recording(service, project, analysis):
    r = service.reassemble(project)
    x, sr = read_float_wav(r.path)
    assert np.max(np.abs(x - analysis.mix)) <= tolerance(analysis.mix) and sr == analysis.sample_rate
    assert r.check.passed and r.left_out == [] and set(r.tracks) == set(analysis.audio)


def test_a_solo_is_the_stem_bit_by_bit(service, project, analysis):
    r = service.reassemble(project, solo=["bass"])
    np.testing.assert_array_equal(read_float_wav(r.path)[0], analysis.audio["bass"])
    assert r.tracks == ["bass"] and "drums" in r.left_out and "residual" in r.left_out and r.check.passed


def test_muting_leaves_the_rest(service, project, analysis):
    x, _ = read_float_wav(service.reassemble(project, mute=["vocals", "residual"]).path)
    want = analysis.mix.astype(np.float64) - analysis.audio["vocals"] - analysis.audio["residual"]
    assert np.max(np.abs(x - want)) <= 2 * tolerance(analysis.mix)


def test_solo_and_mute_together(service, project):
    assert service.reassemble(project, solo=["bass", "drums"], mute=["drums"]).tracks == ["bass"]


def test_some_bars(service, project, analysis):
    r = service.reassemble(project, solo=["bass"], bars=(2, 3))
    x, sr = read_float_wav(r.path)
    a, b = round(2.0 * sr), round(6.0 * sr)
    np.testing.assert_array_equal(x, analysis.audio["bass"][:, a:b])
    assert (r.start_sec, r.end_sec) == (2.0, 6.0) and r.check.passed


def test_some_seconds(service, project, analysis):
    r = service.reassemble(project, seconds=(1.25, 1.75))
    x, sr = read_float_wav(r.path)
    want = analysis.mix[:, round(1.25 * sr) : round(1.75 * sr)]
    assert x.shape == want.shape and np.max(np.abs(x - want)) <= tolerance(analysis.mix)


def test_an_end_past_the_recording_is_its_end(service, project):
    assert service.reassemble(project, seconds=(7, 99)).end_sec == pytest.approx(8)


def test_blocks_leave_no_seam(service, project, analysis, monkeypatch):
    monkeypatch.setattr(render, "BLOCK", 1009)
    x, sr = read_float_wav(service.reassemble(project, solo=["vocals", "bass"], seconds=(0.5, 2.5)).path)
    want = (analysis.audio["vocals"].astype(np.float64) + analysis.audio["bass"])[:, sr // 2 : 5 * sr // 2].astype(np.float32)
    np.testing.assert_array_equal(x, want)


@pytest.mark.parametrize(
    ("asked", "says"),
    [
        ({"solo": ["guitar"]}, "tracks are"),
        ({"mute": ["guitar"]}, "tracks are"),
        ({"solo": ["bass"], "mute": ["bass"]}, "nothing is left"),
        ({"solo": []}, "nothing is left"),
        ({"bars": (9, 12)}, "there are no bars"),
        ({"seconds": (3, 3)}, "after the start"),
        ({"seconds": (50, 60)}, "8.0 s long"),
        ({"seconds": (-1, 2)}, "start"),
        ({"bars": (1, 2), "seconds": (1, 2)}, "either"),
        ({"output": "a.mp3"}, "wav"),
    ],
)
def test_requests_that_make_no_sense(service, project, home, asked, says):
    with pytest.raises((ValueError, KeyError), match=says):
        service.reassemble(project, **asked)
    assert not list(home.rglob("*.part")) and not (project.root / "renders").exists()


def test_a_stem_that_was_tampered_with_is_never_passed_off_as_the_recording(service, project, analysis):
    write_float_wav(project.root / "stems" / "bass.wav", analysis.audio["bass"] * 1.01, analysis.sample_rate)
    for asked in ({}, {"solo": ["drums"]}):
        with pytest.raises(BundleError, match="do not add up"):
            service.reassemble(project, **asked)
    assert not list((project.root / "renders").glob("*"))


class TestWhereItGoes:
    def test_by_default_into_the_project_under_a_name_that_says_what_it_is(self, service, project):
        r = service.reassemble(project, solo=["bass", "drums"], bars=(1, 2))
        assert r.path == project.root / "renders" / "drums+bass_bars-1-2.wav", "in the order of the project"
        assert service.reassemble(project, solo=["bass", "drums"], bars=(1, 2)).path.name == "drums+bass_bars-1-2-2.wav"
        assert service.reassemble(project, mute=["vocals"]).path.name == "without-vocals.wav"
        assert service.reassemble(project, seconds=(0, 1)).path.name == "all_0.00-1.00s.wav"

    def test_the_project_stays_valid(self, service, project):
        service.reassemble(project)
        assert service.open(project.root).verify() == []

    def test_a_place_of_ones_own(self, service, project, home):
        assert service.reassemble(project, output="mixes/a.wav").path == home / "mixes" / "a.wav"

    def test_nothing_is_ever_replaced(self, service, project, home):
        (home / "a.wav").write_bytes(b"mine")
        with pytest.raises(BundleError, match="already exists"):
            service.reassemble(project, output="a.wav")
        assert (home / "a.wav").read_bytes() == b"mine"

    @pytest.mark.parametrize("output", ["../a.wav", "/tmp/a.wav", "song.stemsight/stems/bass.wav", "song.stemsight/original.wav"])
    def test_never_outside_and_never_over_what_was_captured(self, service, project, output):
        with pytest.raises(NotAllowed):
            service.reassemble(project, output=output)

    def test_a_person_may_write_anywhere(self, home, tmp_path_factory):
        out = tmp_path_factory.mktemp("elsewhere") / "a.wav"
        service = SceneService()
        assert service.reassemble(service.open(home / "song.stemsight"), output=out).path == out
