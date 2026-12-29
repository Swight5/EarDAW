"""Puts tracks back together: all of them, some of them, or all but some, for the whole recording or a part of it.

The sum of what is written and of what was left out must be the original, sample by sample. Otherwise nothing is written,
so no result can ever claim to be the recording when a file of the project was changed.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stemsight.audit.residual import TOLERANCE, NullTest
from stemsight.folders import RENDERS
from stemsight.project import BundleError, ProjectReader

BLOCK = 2**18  # frames at a time, so that an hour needs no more memory than a minute


@dataclass(frozen=True, slots=True)
class Render:
    path: Path
    tracks: list[str]
    left_out: list[str]
    start_sec: float
    end_sec: float
    sample_rate: int
    peak_dbfs: float | None  # None for silence
    check: NullTest


@dataclass(frozen=True, slots=True)
class Plan:
    tracks: list[str]
    left_out: list[str]
    first: int
    last: int
    name: str


def plan(
    project: ProjectReader,
    solo: Sequence[str] | None = None,
    mute: Sequence[str] | None = None,
    bars: tuple[int, int] | None = None,
    seconds: tuple[float, float] | None = None,
) -> Plan:
    """What to mix, or a clear reason why that makes no sense."""
    from stemsight.views.select import bar_span

    scene, meta = project.scene, project.scene.meta
    for name in (*(solo or ()), *(mute or ())):
        scene.track(name)  # an unknown one lists those that exist
    there = [t.name for t in scene.tracks if t.stem_audio_path or t.role == "residual"]
    tracks = [n for n in there if (solo is None or n in solo) and n not in (mute or ())]
    if not tracks:
        raise ValueError("nothing is left to play; name at least one track that is not muted")
    if bars and seconds:
        raise ValueError("choose either bars or seconds")
    start, end = bar_span(scene, bars) if bars else seconds or (0.0, meta.duration_sec)
    if not 0 <= start < meta.duration_sec:
        raise ValueError(f"the start {start:g} s is not in the recording, which is {meta.duration_sec:.1f} s long")
    if end <= start:
        raise ValueError("the end must be after the start")
    name = "+".join(tracks) if solo is not None else "without-" + "+".join(mute) if mute else "all"
    where = f"_bars-{bars[0]}-{bars[1]}" if bars else f"_{start:.2f}-{end:.2f}s" if seconds else ""
    first, last = round(start * meta.sample_rate), min(meta.duration_samples, round(end * meta.sample_rate))
    return Plan(tracks, [n for n in there if n not in tracks], first, max(last, first + 1), name[:100] + where)


def publish(part: Path, target: Path) -> None:
    """Give a finished file its name. A file that has this name already is never replaced."""
    try:
        os.link(part, target)
        os.unlink(part)
    except FileExistsError as e:
        raise BundleError(f"{target} already exists; choose another name") from e
    except OSError:  # a disk without hard links
        if target.exists():
            raise BundleError(f"{target} already exists; choose another name") from None
        os.rename(part, target)


def publish_new(part: Path, folder: Path, name: str, suffix: str = ".wav") -> Path:
    """Like `publish`, under the first free name: name.wav, name-2.wav and so on."""
    for n in range(1, 10_000):
        target = folder / f"{name}{f'-{n}' if n > 1 else ''}{suffix}"
        if not target.exists():
            try:
                publish(part, target)
            except BundleError:  # somebody took it just now
                continue
            return target
    raise BundleError(f"{folder} is full of files called {name}")


def write(project: ProjectReader, p: Plan, target: Path | None = None, renders: Path | None = None) -> Render:
    """Mix, check against the original, and only then let the file appear. An existing file is never replaced."""
    from stemsight.live.capture import Spool

    sr, folder = project.scene.meta.sample_rate, target.parent if target else renders or project.root / RENDERS
    if target and target.exists():
        raise BundleError(f"{target} already exists; choose another name")
    made = [f for f in (folder, *folder.parents) if not f.exists()]
    folder.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(".part", ".render-", folder)
    os.close(handle)
    part, error, loudest, peak = Path(name), 0.0, 0.0, 0.0
    try:
        with Spool(part, sr, project.part(None, 0, 1).shape[0]) as out:
            for a in range(p.first, p.last, BLOCK):
                b = min(p.last, a + BLOCK)
                original = project.part(None, a, b)
                total, rest = np.zeros(original.shape, np.float64), np.zeros(original.shape, np.float64)
                for names, into in ((p.tracks, total), (p.left_out, rest)):
                    for n in names:
                        into += project.part(n, a, b)
                mixed = total.astype(np.float32)
                error = max(error, float(np.max(np.abs(mixed + rest - original))))
                loudest = max(loudest, float(np.max(np.abs(original))), float(np.max(np.abs(rest))))
                peak = max(peak, float(np.max(np.abs(mixed))))
                out.append(mixed)
        tolerance = TOLERANCE * max(1.0, loudest, peak)
        if not error <= tolerance:  # also when it is NaN
            raise BundleError(f"the tracks do not add up to the original: off by {error:.3g}, allowed {tolerance:.3g}; run `stemsight verify {project.root}`")
        os.chmod(part, 0o644)
        if target:
            publish(part, target)
        final = target or publish_new(part, folder, p.name)
    except BaseException:
        part.unlink(missing_ok=True)
        for f in made:  # leave no empty folder behind
            if f.exists() and not any(f.iterdir()):
                f.rmdir()
        raise
    return Render(final, p.tracks, p.left_out, p.first / sr, p.last / sr, sr, 20 * float(np.log10(peak)) if peak else None, NullTest(error, tolerance, True))
