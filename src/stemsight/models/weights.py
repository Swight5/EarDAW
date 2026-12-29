"""Pinned model files. Nothing is used until its SHA-256 matches."""

from __future__ import annotations

import hashlib
import http.client
import os
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path


class WeightError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Weight:
    name: str
    url: str
    sha256: str
    size: int
    license: str | None  # SPDX identifier, or None when the authors state none
    license_note: str


_HF = "https://huggingface.co"
_BASE = f"{_HF}/Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
_TURBO = f"{_HF}/dropbox-dash/faster-whisper-large-v3-turbo/resolve/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
_TURBO_MLX = f"{_HF}/mlx-community/whisper-large-v3-turbo/resolve/a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
_MOONSHINE = f"{_HF}/csukuangfj2/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/resolve/d1e6c30921780b8508d04b492dfb3ce8a51605d4"
_MOON = "Moonshine by Useful Sensors. The English models are MIT. ONNX conversion by the k2-fsa project."
_WHISPER = "OpenAI Whisper, MIT. This CTranslate2 conversion is also marked MIT."
_WHISPER_MLX = "OpenAI Whisper, MIT. The MLX conversion's own page states no license."

MANIFEST: dict[str, Weight] = {
    w.name: w
    for w in [
        Weight(
            "htdemucs.safetensors",
            "https://huggingface.co/adefossez/HTDemucs/resolve/cbc8a9b1a87023b7fd74e7b3412e6321c0eab003/955717e8.safetensors",
            "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd",
            84025440,
            None,
            "The Demucs code is MIT. The authors do not state a license for these weights.",
        ),
        Weight(
            "beat_this-final0.ckpt",
            "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
            "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331",
            81058141,
            "MIT",
            "beat_this (Foscarin, Schlueter and Widmer, 2024), MIT.",
        ),
        Weight("whisper-base-ct2/model.bin", f"{_BASE}/model.bin", "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9", 145217532, "MIT", _WHISPER),
        Weight("whisper-base-ct2/config.json", f"{_BASE}/config.json", "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a", 2309, "MIT", _WHISPER),
        Weight("whisper-base-ct2/tokenizer.json", f"{_BASE}/tokenizer.json", "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab", 2203239, "MIT", _WHISPER),
        Weight("whisper-base-ct2/vocabulary.txt", f"{_BASE}/vocabulary.txt", "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913", 459861, "MIT", _WHISPER),
        Weight("whisper-large-v3-turbo-ct2/model.bin", f"{_TURBO}/model.bin", "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da", 1617884929, "MIT", _WHISPER),
        Weight("whisper-large-v3-turbo-ct2/config.json", f"{_TURBO}/config.json", "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e", 2263, "MIT", _WHISPER),
        Weight("whisper-large-v3-turbo-ct2/preprocessor_config.json", f"{_TURBO}/preprocessor_config.json", "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711", 340, "MIT", _WHISPER),
        Weight("whisper-large-v3-turbo-ct2/tokenizer.json", f"{_TURBO}/tokenizer.json", "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd", 2710337, "MIT", _WHISPER),
        Weight("whisper-large-v3-turbo-ct2/vocabulary.json", f"{_TURBO}/vocabulary.json", "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1", 1068114, "MIT", _WHISPER),
        Weight("whisper-large-v3-turbo-mlx/weights.safetensors", f"{_TURBO_MLX}/weights.safetensors", "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6", 1613977612, "MIT", _WHISPER_MLX),
        Weight("moonshine-tiny-en/encoder_model.ort", f"{_MOONSHINE}/encoder_model.ort", "94e90a4654fc45cdfedb77c4c08e1739f48862998e58fada384b25118134f221", 13281600, "MIT", _MOON),
        Weight("moonshine-tiny-en/decoder_model_merged.ort", f"{_MOONSHINE}/decoder_model_merged.ort", "cf524c4862d36e9e5ab032eddc73637efd822d70e868ac575cf1a46e1e4708a0", 30412256, "MIT", _MOON),
        Weight("moonshine-tiny-en/tokens.txt", f"{_MOONSHINE}/tokens.txt", "2870d843e14c1e187bf1913a521562a63b53933814bd7f2145120468f494a049", 549350, "MIT", _MOON),
        Weight(
            "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
            "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a",
            17626723,
            "Apache-2.0",
            "Wake phrase detector by the k2-fsa project, trained on GigaSpeech. Its own page states Apache-2.0.",
        ),
        Weight("whisper-large-v3-turbo-mlx/config.json", f"{_TURBO_MLX}/config.json", "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379", 268, "MIT", _WHISPER_MLX),
    ]
}


def default_cache() -> Path:
    if custom := os.environ.get("STEMSIGHT_CACHE"):
        return Path(custom)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "stemsight"


def is_offline() -> bool:
    return os.environ.get("STEMSIGHT_OFFLINE", "") not in ("", "0")


def _sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def is_cached(weight: Weight, cache: Path | None = None) -> bool:
    p = (cache or default_cache()) / "weights" / weight.name
    return p.is_file() and p.stat().st_size == weight.size


@dataclass(frozen=True, slots=True)
class Model:
    """What a person needs to know about a download. A model that consists of several files counts as one."""

    name: str
    size: int  # bytes
    license: str | None
    license_note: str
    cached: bool


def model_list(weights: Iterable[Weight], cache: Path | None = None) -> list[Model]:
    groups: dict[str, list[Weight]] = {}
    for w in weights:
        groups.setdefault(w.name.split("/")[0], []).append(w)
    return [
        Model(name, sum(w.size for w in files), files[0].license, files[0].license_note, all(is_cached(w, cache) for w in files))
        for name, files in groups.items()
    ]


def folder_files(name: str) -> list[Weight]:
    """Every manifest file under `name/`: a model that needs several files."""
    files = [w for w in MANIFEST.values() if w.name.startswith(f"{name}/")]
    if not files:
        raise KeyError(f"no model folder {name!r} in the weight manifest")
    return files


def unpacked(archive: Path, names: Iterable[str]) -> Path:
    """A folder with these files out of a verified .tar.bz2. Only their base names count, so an archive cannot write anywhere else."""
    folder = archive.with_name(archive.name.removesuffix(".tar.bz2"))
    missing = {n for n in names if not (folder / n).is_file()}
    if missing:
        folder.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1]
                if name in missing and (source := tar.extractfile(member)):
                    part = folder / f"{name}.part"
                    part.write_bytes(source.read())
                    os.replace(part, folder / name)
                    missing.discard(name)
        if missing:
            raise WeightError(f"{archive.name} does not contain {', '.join(sorted(missing))}")
    return folder


def folder_is_cached(name: str, cache: Path | None = None) -> bool:
    return all(is_cached(w, cache) for w in folder_files(name))


def _pull(weight: Weight, part: Path, progress: Callable[[float], None]) -> None:
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(weight.url, headers={"User-Agent": "stemsight", **({"Range": f"bytes={have}-"} if have else {})})
    with urllib.request.urlopen(req, timeout=30) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
        while chunk := r.read(1 << 18):
            f.write(chunk)
            progress(min(1.0, f.tell() / weight.size))


def fetch(
    weight: Weight | str,
    cache: Path | None = None,
    attempts: int = 6,
    retry_delay: float = 2.0,
    progress: Callable[[float], None] = lambda _: None,
) -> Path:
    """Return a verified local copy, downloading or resuming if needed.

    `attempts` counts tries that bring no new data, so a slow link that keeps dropping still finishes.
    """
    w = MANIFEST[weight] if isinstance(weight, str) else weight
    path = (cache or default_cache()) / "weights" / w.name
    part = path.with_name(path.name + ".part")
    if path.is_file() and path.stat().st_size == w.size and _sha(path) == w.sha256:
        return path
    if is_offline():
        raise WeightError(f"{w.name} is not downloaded and STEMSIGHT_OFFLINE is set (offline mode)")
    path.parent.mkdir(parents=True, exist_ok=True)
    error: Exception | None = None
    failed = 0
    size = part.stat().st_size if part.exists() else 0
    while failed < attempts:
        before = size
        try:
            _pull(w, part, progress)
        except (OSError, urllib.error.URLError, http.client.HTTPException) as e:
            error = e
        size = part.stat().st_size if part.exists() else 0
        failed = 0 if size > before else failed + 1
        if size >= w.size:
            if size == w.size and _sha(part) == w.sha256:
                os.replace(part, path)
                return path
            part.unlink()
            raise WeightError(f"{w.name} failed its checksum and was deleted; nothing was cached")
        time.sleep(retry_delay * (failed + 1))
    raise WeightError(f"could not download {w.url} after {attempts} attempts: {error or 'connection closed early'}")


def fetch_folder(
    name: str,
    cache: Path | None = None,
    attempts: int = 6,
    retry_delay: float = 2.0,
    progress: Callable[[float], None] = lambda _: None,
) -> Path:
    """Fetch every file of a multi-file model and return its folder."""
    files = folder_files(name)
    total, done = sum(w.size for w in files), 0
    for w in files:
        fetch(w, cache, attempts, retry_delay, lambda f, w=w, done=done: progress((done + f * w.size) / total))  # type: ignore[misc]
        done += w.size
    return (cache or default_cache()) / "weights" / name
