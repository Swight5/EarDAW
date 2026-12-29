"""Which projects there are in the allowed folders."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from stemsight.folders import Folders, NotAllowed

DEPTH = 6  # folders below an allowed one
MOST = 20_000  # folders looked at in all
_ID = re.compile(r'"project_id"\s*:\s*"([a-z0-9][a-z0-9_-]{2,63})"')


@dataclass(frozen=True, slots=True)
class ProjectEntry:
    project_id: str
    path: Path
    changed: float  # seconds since 1970


def _id_of(scene: Path) -> str | None:
    """The ID, from the first lines if possible: a long recording has a scene of many megabytes."""
    try:
        with open(scene, encoding="utf-8") as f:
            head = f.read(2048)
            if '"schema_version"' in head and (m := _ID.search(head)):
                return m[1]
            data = json.loads(head + f.read())
        found = data["project_id"] if "schema_version" in data else ""
        return found if _ID.fullmatch(f'"project_id":"{found}"') else None
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def findable(folders: Folders, folder: Path) -> Path:
    """`folder`, or the closest one around it in which `projects_in` finds a new project."""
    found: list[Path] = []
    for root in folders.roots:
        if not folder.is_relative_to(root):
            continue
        here = root
        for name in ("", *folder.relative_to(root).parts[: DEPTH - 1]):
            if name.startswith(".") or (here / name / "scene.json").is_file():
                break
            here = here / name
            found.append(here)
    if not found:
        raise NotAllowed(f"{folder} lies in a project, and nothing can be written beside that; allow the folder around it")
    return max(found, key=lambda p: len(p.parts))


def projects_in(folders: Folders) -> list[ProjectEntry]:
    """Every project, the one that changed last first. Links and hidden folders are not followed."""
    found: dict[Path, ProjectEntry] = {}
    left = MOST
    for root in folders.roots:
        for here, names, files in os.walk(root):
            path, left = Path(here), left - 1
            if "scene.json" in files and (project_id := _id_of(path / "scene.json")):
                found[path] = ProjectEntry(project_id, path, (path / "scene.json").stat().st_mtime)
                names.clear()
            elif len(path.relative_to(root).parts) >= DEPTH or left <= 0:
                names.clear()
            else:
                names[:] = sorted(n for n in names if not n.startswith("."))
    return sorted(found.values(), key=lambda p: (-p.changed, str(p.path)))
