"""Pinned model files. Nothing is used until its SHA-256 matches."""

from __future__ import annotations

import hashlib
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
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
    """Return a verified local copy, downloading or resuming if needed."""
    w = MANIFEST[weight] if isinstance(weight, str) else weight
    folder = (cache or default_cache()) / "weights"
    path, part = folder / w.name, folder / f"{w.name}.part"
    if path.is_file() and path.stat().st_size == w.size and _sha(path) == w.sha256:
        return path
    if is_offline():
        raise WeightError(f"{w.name} is not downloaded and STEMSIGHT_OFFLINE is set (offline mode)")
    folder.mkdir(parents=True, exist_ok=True)
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            _pull(w, part, progress)
        except (OSError, urllib.error.URLError) as e:
            error = e
        size = part.stat().st_size if part.exists() else 0
        if size >= w.size:
            if size == w.size and _sha(part) == w.sha256:
                os.replace(part, path)
                return path
            part.unlink()
            raise WeightError(f"{w.name} failed its checksum and was deleted; nothing was cached")
        time.sleep(retry_delay * (attempt + 1))
    raise WeightError(f"could not download {w.url} after {attempts} attempts: {error or 'connection closed early'}")
