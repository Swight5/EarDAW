import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stemsight.ingest import AudioFileError, load_audio
from stemsight.ingest.files import converters
from tests.synth.audio import SR, click_track, stereo

CLICKS, BEATS = click_track(120, 4)
X = stereo(CLICKS)


def first_click(x, sr):
    return int(np.argmax(np.abs(x[0]) > 0.2)) / sr


@pytest.mark.parametrize("ext, subtype", [("wav", "PCM_16"), ("wav", "PCM_24"), ("wav", "FLOAT"), ("flac", "PCM_24")])
@pytest.mark.parametrize("sr", [44100, 48000])
def test_lossless_formats_keep_rate_shape_and_samples(tmp_path, ext, subtype, sr):
    p = tmp_path / f"a.{ext}"
    sf.write(p, X.T, sr, subtype=subtype)
    a = load_audio(p)
    assert a.sample_rate == sr and a.samples.dtype == np.float32 and a.samples.shape == X.shape
    assert np.max(np.abs(a.samples - X)) < 2**-14


def test_float_overs_are_not_clipped(tmp_path):
    p = tmp_path / "hot.wav"
    sf.write(p, (X * 1.8).T, SR, subtype="FLOAT")
    assert load_audio(p).samples.max() > 1.2


@pytest.mark.parametrize("ext, fmt, sub", [("mp3", "MP3", "MPEG_LAYER_III"), ("ogg", "OGG", "VORBIS")])
def test_lossy_formats_stay_time_aligned(tmp_path, ext, fmt, sub):
    p = tmp_path / f"a.{ext}"
    sf.write(p, X.T, SR, format=fmt, subtype=sub)
    a = load_audio(p)
    assert abs(first_click(a.samples, SR) - 0.1) < 0.005
    assert abs(a.samples.shape[1] / SR - 4) < 0.06


M4A = Path(__file__).parents[1] / "fixtures" / "clicks.m4a"  # CLICKS, encoded by afconvert


@pytest.mark.parametrize("converter", ["afconvert", "ffmpeg", "av"])
def test_m4a_goes_through_a_converter_the_computer_has_and_stays_aligned(monkeypatch, converter):
    if converter not in converters():
        pytest.skip(f"{converter} is not on this computer")
    monkeypatch.setattr("stemsight.ingest.files.converters", lambda: [converter])
    a = load_audio(M4A)
    assert a.codec == "m4a" and a.samples.shape[0] == 2 and a.sample_rate == SR and a.samples.dtype == np.float32
    assert abs(first_click(a.samples, SR) - 0.1) < 0.005 and abs(a.samples.shape[1] / SR - 4) < 0.06


def test_without_a_converter_the_error_says_what_to_install(monkeypatch):
    monkeypatch.setattr("stemsight.ingest.files.converters", lambda: [])
    with pytest.raises(AudioFileError, match=r"clicks\.m4a.*ffmpeg.*stemsight\[media\]"):
        load_audio(M4A)


@pytest.mark.parametrize("name", ["-rf.m4a", "a b'c.m4a", "http:x.m4a"])
def test_odd_file_names_are_only_names(tmp_path, monkeypatch, name):
    shutil.copy(M4A, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    assert load_audio(name).samples.shape[0] == 2


@pytest.fixture
def website():
    """(address, list of the paths that were asked for)"""
    asked = []

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_error(404)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("converter", ["afconvert", "ffmpeg", "av"])
def test_a_playlist_cannot_reach_the_network(tmp_path, monkeypatch, website, converter):
    if converter not in converters():
        pytest.skip(f"{converter} is not on this computer")
    monkeypatch.setattr("stemsight.ingest.files.converters", lambda: [converter])
    address, asked = website
    trap = tmp_path / "song.m3u8"
    trap.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\n{address}/part.ts\n#EXT-X-ENDLIST\n")
    with pytest.raises(AudioFileError, match="cannot decode"):
        load_audio(trap)
    assert asked == []


@pytest.mark.parametrize("converter", ["afconvert", "ffmpeg", "av"])
def test_a_playlist_cannot_reach_another_file(tmp_path, monkeypatch, converter):
    """A playlist that calls itself a song could otherwise fetch sound from a folder that agents may not read."""
    if converter not in converters():
        pytest.skip(f"{converter} is not on this computer")
    monkeypatch.setattr("stemsight.ingest.files.converters", lambda: [converter])
    (tmp_path / "private").mkdir()
    sf.write(tmp_path / "private" / "diary.mp3", X.T, SR)
    trap = tmp_path / "song.m4a"
    for text in (
        f"#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\nfile:{tmp_path}/private/diary.mp3\n#EXT-X-ENDLIST\n",
        "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\nprivate/diary.mp3\n#EXT-X-ENDLIST\n",
        "ffconcat version 1.0\nfile private/diary.mp3\n",
    ):
        trap.write_text(text)
        with pytest.raises(AudioFileError, match="cannot decode"):
            load_audio(trap)


def test_mono_stays_mono(tmp_path):
    sf.write(tmp_path / "m.wav", CLICKS, SR)
    assert load_audio(tmp_path / "m.wav").samples.shape[0] == 1


def test_non_finite_samples_are_zeroed_and_reported(tmp_path):
    x = X.copy()
    x[0, 100:110] = np.nan
    sf.write(tmp_path / "n.wav", x.T, SR, subtype="FLOAT")
    a = load_audio(tmp_path / "n.wav")
    assert np.isfinite(a.samples).all() and "10 non-finite" in a.notes[0]


def test_clear_errors(tmp_path):
    with pytest.raises(AudioFileError, match="does not exist"):
        load_audio(tmp_path / "missing.wav")
    (tmp_path / "junk.wav").write_bytes(b"not audio at all")
    with pytest.raises(AudioFileError, match="junk.wav"):
        load_audio(tmp_path / "junk.wav")
    sf.write(tmp_path / "empty.wav", np.zeros((0, 2)), SR)
    with pytest.raises(AudioFileError, match="no audio"):
        load_audio(tmp_path / "empty.wav")
    with pytest.raises(AudioFileError, match="folder"):
        load_audio(tmp_path)
