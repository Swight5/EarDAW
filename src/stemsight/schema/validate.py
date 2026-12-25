"""Validates scenes against the approved JSON Schema plus rules JSON Schema cannot express."""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from pathlib import PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator

from .models import CritiqueReport, Scene


class SceneInvalid(ValueError):
    pass


@cache
def _validator(name: str) -> Draft202012Validator:
    text = resources.files("stemsight.schema").joinpath(f"{name}.schema.json").read_text("utf-8")
    return Draft202012Validator(json.loads(text))


def check_contract(name: str, data: Any) -> None:
    err = next(iter(_validator(name).iter_errors(data)), None)
    if err:
        raise SceneInvalid(f"{name} breaks its schema at {err.json_path}: {err.message[:300]}")


def _inside_bundle(path: str) -> bool:
    p = PurePosixPath(path)
    return not p.is_absolute() and ".." not in p.parts and "\\" not in path and ":" not in path


def validate_scene(scene: Scene) -> None:
    if sum(t.role == "residual" for t in scene.tracks) != 1:
        raise SceneInvalid("a scene needs exactly one residual track")
    check_contract("scene", scene.model_dump(mode="json"))
    names = [t.name for t in scene.tracks]
    if len(set(names)) != len(names):
        raise SceneInvalid("track names must be unique")
    for p in [scene.meta.original_audio_path, *(q for t in scene.tracks for q in (t.stem_audio_path, t.midi_path) if q)]:
        if not _inside_bundle(p):
            raise SceneInvalid(f"path {p!r} must stay inside the project bundle")

    sr = scene.meta.sample_rate
    timed: list[Any] = [*scene.timeline_sections]
    ids: list[str] = []
    for t in scene.tracks:
        for e in t.events:
            ids.append(e.id)
            timed.append(e)
            timed.extend(getattr(e, "words", []))
    for x in timed:
        label = getattr(x, "id", None) or getattr(x, "text", "item")
        if x.end_sample < x.start_sample:
            raise SceneInvalid(f"{label} ends before it starts")
        if abs(x.start_sec * sr - x.start_sample) > 1.5 or abs(x.end_sec * sr - x.end_sample) > 1.5:
            raise SceneInvalid(f"{label}: seconds and samples disagree")
    if len(set(ids)) != len(ids):
        raise SceneInvalid("event ids must be unique")

    a = scene.residual_audit
    if a.residual_pct is not None and a.named_tracks_pct is not None:
        if abs(a.residual_pct + a.named_tracks_pct - 100) > 1e-3:
            raise SceneInvalid("energy shares must sum to 100%")


def validate_critique(report: CritiqueReport) -> None:
    check_contract("critique", report.model_dump(mode="json"))
