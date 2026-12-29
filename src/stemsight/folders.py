"""The folders that agents and the studio may use. A person at the command line is not limited; a program is.

Every path is resolved first, links included, and compared afterwards. Inside a project only `renders/` can be written, so
that nothing a front end does can change what was captured.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from stemsight.plugins import PluginError

RENDERS = "renders"
LONGEST = 4096


class NotAllowed(PluginError):
    """A path outside the folders that the owner has allowed."""


def _resolved(path: Path, name: str) -> Path:
    try:
        return path.expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as e:  # a loop of links, no such user, or a zero byte
        raise NotAllowed(f"{name!r} is not a path that can be used") from e


def project_around(path: Path) -> Path | None:
    """The innermost project folder that `path` lies in, or is."""
    return next((p for p in (path, *path.parents) if (p / "scene.json").is_file()), None)


@dataclass(frozen=True, slots=True)
class Folders:
    roots: tuple[Path, ...]

    @classmethod
    def of(cls, paths: Iterable[str | Path]) -> Folders:
        roots = []
        for given in paths:
            path = Path(given)
            if not path.is_absolute() and not str(given).startswith("~"):
                raise NotAllowed(f"{given} must be a full path, such as ~/Music")
            root = _resolved(path, str(given))
            if root == Path(root.anchor):
                raise NotAllowed(f"{given} is the whole disk; choose a folder in it")
            if not root.exists():
                raise NotAllowed(f"{given} does not exist")
            if not root.is_dir():
                raise NotAllowed(f"{given} is not a folder")
            roots.append(root)
        if not roots:
            raise NotAllowed("no folder is allowed")
        return cls(tuple(dict.fromkeys(roots)))

    @property
    def home(self) -> Path:
        """Where relative paths begin and new projects go."""
        return self.roots[0]

    def _inside(self, path: str | Path) -> list[Path]:
        """Where `path` may point: one place for a full path, one in each folder for a relative path."""
        text = str(path)
        if not text.strip() or len(text) > LONGEST:
            raise NotAllowed("this is not a path that can be used")
        whole = Path(text).is_absolute() or text.startswith("~")
        places = [_resolved(Path(text) if whole else root / text, text) for root in (self.roots[:1] if whole else self.roots)]
        inside = [p for p in places if any(p.is_relative_to(root) for root in self.roots)]
        if not inside:
            raise NotAllowed(f"{text} is outside the folders that may be used here: {', '.join(map(str, self.roots))}")
        return inside

    def existing(self, path: str | Path) -> Path:
        """The file or folder that `path` names."""
        places = self._inside(path)
        for p in places:
            if p.exists():
                return p
        raise NotAllowed(f"{path} does not exist")

    def new(self, path: str | Path, project_itself: bool = False) -> Path:
        """Where something new may be written as `path`. With `project_itself`, that may also be a project that is there already."""
        place = self._inside(path)[0]
        if place in self.roots:
            raise NotAllowed(f"{path} is an allowed folder itself; name something in it")
        project = project_around(place)
        if project_itself and project and place == project and not project_around(project.parent):
            return place
        if project and (place == project or place.relative_to(project).parts[0] != RENDERS or place == project / RENDERS):
            raise NotAllowed(f"inside a project, only its {RENDERS} folder can be written: {project / RENDERS}")
        return place


def allowed(given: Iterable[str | Path], settings: Iterable[str]) -> Folders:
    """The folders for a program: those named at its start and in the settings, or else one of its own, ~/StemSight."""
    if named := [*given, *settings]:
        return Folders.of(named)
    own = Path.home() / "StemSight"
    own.mkdir(exist_ok=True)
    return Folders.of([own])
