"""Decodes audio files to float32 (channels, frames) at their own sample rate.

libsndfile reads WAV, FLAC, OGG, MP3, AIFF and CAF. Other formats, such as M4A and the sound of a video, go through a
converter that is already on the computer: `afconvert`, which every Mac has, an installed `ffmpeg`, or PyAV. PyAV is not
part of core, because the FFmpeg inside its wheels includes GPL libraries.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

import numpy as np

MIN_RATE, MAX_RATE = 8000, 192000
# FFmpeg also reads playlists, and those can point to a network address or to any other file on the disk. Neither may ever
# be opened, so it gets no protocol but files, and only formats that hold their sound themselves.
FORMATS = "mov,matroska,avi,flv,asf,mpegts,mpeg,mpegvideo,aac,ac3,eac3,ape,wv,amr,caf,dts,tta,tak,wav,w64,mp3,flac,ogg,aiff,au,3dostr,mpc,mpc8,shn,oma,voc"
FILES_ONLY = {"protocol_whitelist": "file", "format_whitelist": FORMATS}
CONVERT_TIMEOUT_SEC = 900


class AudioFileError(ValueError):
    pass


@dataclass
class LoadedAudio:
    samples: np.ndarray
    sample_rate: int
    codec: str
    notes: list[str] = field(default_factory=list)


def converters() -> list[str]:
    """What this computer has for the formats that libsndfile cannot read, best first."""
    return [name for name in ("afconvert", "ffmpeg") if shutil.which(name)] + (["av"] if find_spec("av") else [])


def _soundfile(path: Path) -> LoadedAudio:
    import soundfile as sf

    with sf.SoundFile(path) as f:
        x = f.read(dtype="float32", always_2d=True).T
        return LoadedAudio(np.ascontiguousarray(x), f.samplerate, f"{f.format}/{f.subtype}".lower())


def _program(name: str, path: Path) -> LoadedAudio:
    with tempfile.TemporaryDirectory(prefix="eardaw-") as folder:
        out = Path(folder) / "audio.caf"
        if name == "afconvert":
            args = ["-f", "caff", "-d", "LEF32", str(path), str(out)]
        else:  # "file:" keeps a name such as "http:x.m4a" from being taken for an address
            args = ["-nostdin", "-v", "error", *(part for name, value in FILES_ONLY.items() for part in (f"-{name}", value)), "-i", f"file:{path}", "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "caf", str(out)]  # fmt: skip
        done = subprocess.run([shutil.which(name) or name, *args], capture_output=True, stdin=subprocess.DEVNULL, timeout=CONVERT_TIMEOUT_SEC)
        if done.returncode or not out.exists():
            said = (done.stderr or done.stdout).decode("utf-8", "replace").strip().splitlines()
            raise AudioFileError(said[-1] if said else f"{name} stopped with code {done.returncode}")
        return _soundfile(out)


def _pyav(path: Path) -> LoadedAudio:
    import av  # pyright: ignore[reportMissingImports]

    with av.open(str(path), options=FILES_ONLY) as container:
        if not container.streams.audio:
            raise AudioFileError("it has no audio stream")
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate
        resampler = av.AudioResampler(format="fltp", layout=stream.codec_context.layout.name, rate=rate)
        parts = [out.to_ndarray() for frame in container.decode(stream) for out in resampler.resample(frame)]
        parts += [out.to_ndarray() for out in resampler.resample(None)]
    if not parts:
        raise AudioFileError("it contains no audio")
    return LoadedAudio(np.concatenate(parts, axis=1).astype(np.float32), rate, "")


def _convert(path: Path) -> LoadedAudio:
    names, reason = converters(), ""
    if not names:
        raise AudioFileError(f"cannot decode {path.name}: this needs ffmpeg (https://ffmpeg.org). Install it, or run: pip install 'eardaw[media]'")
    for name in names:
        try:
            audio = _pyav(path) if name == "av" else _program(name, path)
        except Exception as e:  # every converter fails in its own way; the next one may still read the file
            reason = str(e)
        else:
            audio.codec = path.suffix.lstrip(".").lower() or "unknown"
            return audio
    raise AudioFileError(f"cannot decode {path.name}: {reason}")


def load_audio(path: str | Path) -> LoadedAudio:
    import soundfile as sf

    path = Path(path).absolute()  # so that no program takes a file name for an option
    if path.is_dir():
        raise AudioFileError(f"{path} is a folder, not an audio file")
    if not path.exists():
        raise AudioFileError(f"{path} does not exist")
    try:
        audio = _soundfile(path)
    except (sf.LibsndfileError, RuntimeError):
        audio = _convert(path)
    x = audio.samples
    if x.shape[1] == 0:
        raise AudioFileError(f"{path.name} contains no audio")
    if not MIN_RATE <= audio.sample_rate <= MAX_RATE:
        raise AudioFileError(f"{path.name} is at {audio.sample_rate} Hz; supported rates are {MIN_RATE} to {MAX_RATE} Hz")
    bad = ~np.isfinite(x)
    if n := int(bad.sum()):
        x[bad] = 0
        audio.notes.append(f"{n} non-finite samples in {path.name} were replaced with silence")
    return audio
