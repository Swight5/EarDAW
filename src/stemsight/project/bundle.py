"""The .stemsight project folder: written to a temporary sibling, then swapped in whole."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from types import TracebackType

import numpy as np
from pydantic import ValidationError

from stemsight.audit.residual import NullTest, Stems, null_test
from stemsight.plugins import AudioBuffer
from stemsight.schema import (
    CritiqueReport,
    Scene,
    check_contract,
    validate_critique,
    validate_scene,
)


class BundleError(Exception):
    pass


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def is_project(path: Path) -> bool:
    try:
        return "schema_version" in json.loads((path / "scene.json").read_text("utf-8"))
    except (OSError, ValueError):
        return False


@contextmanager
def _reading(path: Path) -> Iterator[None]:
    """Turns whatever goes wrong while reading a file into one line that names it."""
    try:
        yield
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise BundleError(f"{path} is damaged: {where + ': ' if where else ''}{first['msg']}") from e
    except (ValueError, struct.error, EOFError, RecursionError) as e:
        raise BundleError(f"{path} is damaged: {(str(e) or type(e).__name__).splitlines()[0]}") from e


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise BundleError(f"{rel!r} points outside the project")
    return p


def write_float_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """32-bit float WAV with no timestamp, so equal audio gives equal bytes."""
    if samples.nbytes >= 2**32 - 4096:
        raise BundleError(f"{path.name} would exceed the 4 GB WAV limit; split the recording")
    from scipy.io import wavfile

    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, np.ascontiguousarray(samples.T, dtype="<f4"))


def read_float_wav(path: Path) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile

    sr, x = wavfile.read(path)
    if x.dtype != np.float32:
        raise BundleError(f"{path.name} is not 32-bit float")
    return np.ascontiguousarray(np.atleast_2d(x.T)), int(sr)


def check_target(target: Path, overwrite: bool) -> None:
    """Raise unless a project may be written to `target`."""
    if not target.exists():
        return
    if not overwrite:
        raise BundleError(f"{target} already exists; pass overwrite to replace it")
    if not is_project(target):
        raise BundleError(f"{target} is not a StemSight project, so it will not be replaced")


class ProjectWriter:
    def __init__(self, target: str | Path, overwrite: bool = False):
        self.target = Path(target)
        self.overwrite = overwrite
        self.root = Path()
        self._published = False

    def __enter__(self) -> ProjectWriter:
        check_target(self.target, self.overwrite)
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=f".{self.target.name}.", dir=self.target.parent))
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        if not self._published:
            shutil.rmtree(self.root, ignore_errors=True)

    def path(self, rel: str) -> Path:
        p = _inside(self.root, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_audio(self, rel: str, samples: np.ndarray, sample_rate: int) -> str:
        p = self.path(rel)
        write_float_wav(p, samples, sample_rate)
        return sha256_file(p)

    def write_json(self, rel: str, data: object) -> None:
        self.path(rel).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")

    def append_revision(self, diff: dict[str, object]) -> None:
        check_contract("revision", diff)
        with open(self.path("revisions.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(diff, ensure_ascii=False) + "\n")

    def publish(self, scene: Scene, critique: CritiqueReport | None = None) -> None:
        """Validate everything from the files on disk, then swap the project in."""
        validate_scene(scene)
        self.write_json("scene.json", scene.model_dump(mode="json"))
        if critique:
            validate_critique(critique)
            self.write_json("critique.json", critique.model_dump(mode="json"))
        if problems := ProjectReader(self.root).verify():
            raise BundleError("project not published: " + "; ".join(problems))
        os.chmod(self.root, 0o755)
        old = None
        if self.target.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{self.target.name}.old.", dir=self.target.parent)) / "p"
            os.rename(self.target, old)
        try:
            os.rename(self.root, self.target)
        except OSError:
            if old:
                os.rename(old, self.target)
            raise
        self._published = True
        if old:
            shutil.rmtree(old.parent, ignore_errors=True)


class ProjectReader:
    def __init__(self, path: str | Path):
        self.root = Path(path)
        if not (self.root / "scene.json").is_file():
            raise BundleError(f"{path} is not a StemSight project")

    @cached_property
    def scene(self) -> Scene:
        path, ours = _inside(self.root, "scene.json"), Scene.model_fields["schema_version"].default
        with _reading(path):
            data = json.loads(path.read_text("utf-8"))
            if not isinstance(data, dict) or "schema_version" not in data:
                raise ValueError("it does not say which schema_version it has")
            if data["schema_version"] != ours:
                raise BundleError(
                    f"{self.root} is in project format {data['schema_version']}, and this StemSight reads {ours}; "
                    "use the version of StemSight that wrote it, or analyze its original.wav again"
                )
            scene = Scene.model_validate(data)
            validate_scene(scene)
        return scene

    @cached_property
    def critique(self) -> CritiqueReport | None:
        p = _inside(self.root, "critique.json")
        with _reading(p):
            return CritiqueReport.model_validate_json(p.read_text("utf-8")) if p.exists() else None

    def revisions(self) -> list[dict[str, object]]:
        p = _inside(self.root, "revisions.jsonl")
        with _reading(p):
            return [json.loads(line) for line in p.read_text("utf-8").splitlines() if line] if p.exists() else []

    def file(self, rel: str) -> Path:
        p = _inside(self.root, rel)
        if not p.is_file():
            raise BundleError(f"{rel} is missing from the project")
        return p

    def _read(self, rel: str, held: int | None = None) -> AudioBuffer:
        """`held` is how many samples a file must have at least while the project is still being recorded."""
        path, meta = self.file(rel), self.scene.meta
        with _reading(path), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the length is checked right here
            x, sr = read_float_wav(path)
            if held is not None and x.shape[1] >= held:
                x = x[:, :held]
                x = np.pad(x, ((0, 0), (0, meta.duration_samples - held)))
            if (x.shape[1], sr) != (meta.duration_samples, meta.sample_rate):
                raise ValueError(f"it holds {x.shape[1]} samples at {sr} Hz, and the project {meta.duration_samples} at {meta.sample_rate} Hz")
        return AudioBuffer(x, sr)

    @property
    def is_live(self) -> bool:
        """Still being recorded, or cut off while it was. Files may then be longer or shorter than the scene says."""
        return self.scene.meta.refinement_status != "locked"

    def original(self) -> AudioBuffer:
        return self._read(self.scene.meta.original_audio_path, self.scene.meta.duration_samples if self.is_live else None)

    def audio(self, track_name: str) -> AudioBuffer:
        track, locked = self.scene.track(track_name), self.scene.meta.locked_until_sample
        if self.is_live and track.role == "residual" and not track.stem_audio_path:
            return self.original()
        if track.stem_audio_path is None:
            raise BundleError(f"track {track_name!r} has no audio yet")
        out = self._read(track.stem_audio_path, locked if self.is_live else None)
        if self.is_live and track.role == "residual":  # whatever is not separated yet belongs to the residual
            out.samples[:, locked:] = self.original().samples[:, locked:]
        return out

    def verify(self) -> list[str]:
        """What is wrong with the files, or an empty list."""
        return self.check()[0]

    def check(self) -> tuple[list[str], NullTest]:
        """Recheck the residual rule and the original's hash from the files themselves."""
        problems = []
        meta = self.scene.meta
        original = self.file(meta.original_audio_path)
        if meta.original_sha256 and sha256_file(original) != meta.original_sha256:
            problems.append("the original audio changed since analysis")
        mix = self.original()
        name = next(t.name for t in self.scene.tracks if t.role == "residual")
        stems = Stems([t.name for t in self.scene.tracks if t.stem_audio_path and t.name != name], lambda n: self.audio(n).samples)
        test = null_test(mix.samples, stems, self.audio(name).samples)
        if not test.passed:
            problems.append(f"null test failed: peak error {test.peak_error:.3g}, allowed {test.tolerance:.3g}")
        return problems, test
