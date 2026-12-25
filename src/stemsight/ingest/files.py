"""Decodes audio files to float32 (channels, frames) at their own sample rate. Needs no system ffmpeg."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

MIN_RATE, MAX_RATE = 8000, 192000


class AudioFileError(ValueError):
    pass


@dataclass
class LoadedAudio:
    samples: np.ndarray
    sample_rate: int
    codec: str
    notes: list[str] = field(default_factory=list)


def _soundfile(path: Path) -> LoadedAudio:
    with sf.SoundFile(path) as f:
        x = f.read(dtype="float32", always_2d=True).T
        return LoadedAudio(np.ascontiguousarray(x), f.samplerate, f"{f.format}/{f.subtype}".lower())


def _pyav(path: Path) -> LoadedAudio:
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise AudioFileError(f"{path.name} has no audio stream")
        stream = container.streams.audio[0]
        codec, rate = stream.codec_context.name, stream.codec_context.sample_rate
        resampler = av.AudioResampler(format="fltp", layout=stream.codec_context.layout.name, rate=rate)
        parts = [out.to_ndarray() for frame in container.decode(stream) for out in resampler.resample(frame)]
        parts += [out.to_ndarray() for out in resampler.resample(None)]
    if not parts:
        raise AudioFileError(f"{path.name} contains no audio")
    return LoadedAudio(np.concatenate(parts, axis=1).astype(np.float32), rate, codec)


def load_audio(path: str | Path) -> LoadedAudio:
    path = Path(path)
    if path.is_dir():
        raise AudioFileError(f"{path} is a folder, not an audio file")
    if not path.exists():
        raise AudioFileError(f"{path} does not exist")
    try:
        audio = _soundfile(path)
    except (sf.LibsndfileError, RuntimeError):
        try:
            audio = _pyav(path)
        except AudioFileError:
            raise
        except Exception as e:  # PyAV raises many error types for damaged files
            raise AudioFileError(f"cannot decode {path.name}: {e}") from e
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
