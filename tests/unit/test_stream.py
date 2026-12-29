"""What the studio plays and draws: any part of any track, as a WAV file that is put together while it is read."""

import io
import json

import numpy as np
import pytest
import soundfile as sf

from stemsight.plugins.testing import sample_analysis
from stemsight.project import ProjectReader, save_project
from stemsight.render.peaks import BUCKET, peaks
from stemsight.render.stream import WavView


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return save_project(sample_analysis(), tmp_path_factory.mktemp("p") / "song.stemsight")


@pytest.mark.parametrize("track", [None, "drums", "residual"])
def test_the_whole_view_is_a_wav_file_with_exactly_this_sound(project, track):
    view = WavView(project, track)
    raw = b"".join(view.blocks(0, view.size))
    assert len(raw) == view.size
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    truth = project.original() if track is None else project.audio(track)
    assert sr == truth.sample_rate and np.array_equal(x.T, truth.samples)


def test_any_range_of_bytes_is_the_same_as_in_the_whole(project):
    view = WavView(project, "bass")
    whole = b"".join(view.blocks(0, view.size))
    rng = np.random.default_rng(1)
    cuts = [(0, 1), (57, 59), (0, 58), (58, 58 + 8), (view.size - 1, view.size), (61, 1003), *(sorted(rng.integers(0, view.size, 2)) for _ in range(50))]
    for a, b in cuts:
        assert b"".join(view.blocks(int(a), int(b))) == whole[a:b], (a, b)


def test_blocks_are_small_so_that_an_hour_needs_no_memory(project):
    assert max(len(b) for b in WavView(project, None).blocks(0, 10**9)) <= 2**19


def test_while_recording_the_unseparated_rest_plays_from_the_residual(tmp_path, project):
    """The view goes through the same reader as everything else, so it knows how a live project is put together."""
    from tests.synth.live import record

    x = np.stack([0.2 * np.sin(np.arange(44100 * 3) / 20)] * 2).astype(np.float32)
    record(tmp_path / "live", x, speed=8)
    scene = json.loads((tmp_path / "live" / "scene.json").read_text())
    n = scene["meta"]["duration_samples"]
    scene["meta"] |= {"refinement_status": "refining", "locked_until_sample": n // 2}
    (tmp_path / "live" / "scene.json").write_text(json.dumps(scene))
    live = ProjectReader(tmp_path / "live")
    view = WavView(live, "residual")
    raw = np.frombuffer(b"".join(view.blocks(58, view.size)), "<f4").reshape(-1, 2).T
    assert np.array_equal(raw[:, n // 2 :], live.part(None, n // 2, n))


def test_peaks_are_the_lowest_and_highest_sample_of_every_bucket(project):
    p = peaks(project, "drums")
    x = project.audio("drums").samples
    assert p.dtype == np.dtype("<i2") and p.shape == (-(-x.shape[1] // BUCKET), 2)
    for k in (0, 7, len(p) - 1):
        part = x[:, k * BUCKET : (k + 1) * BUCKET]
        assert p[k] / 32767 == pytest.approx([part.min(), part.max()], abs=1 / 32767)
    assert np.array_equal(peaks(project, "drums", 100), p[100:]) and len(peaks(project, "drums", 10**6)) == 0


def test_peaks_above_full_scale_do_not_wrap_around(tmp_path):
    a = sample_analysis()
    loud = save_project(a, tmp_path / "x")
    loud.part = lambda *_: np.full((2, 512), 3.0, np.float32)
    assert peaks(loud, None).max() == 32767
