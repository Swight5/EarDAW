"""Finds plugins. One broken plugin is reported and never stops the others from loading."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points as installed_entry_points
from pathlib import Path
from typing import Any

from .base import API_VERSION, KINDS, Plugin, ThemePlugin, ThemeTokens

USER_DIR = Path.home() / ".stemsight" / "plugins"


class PluginNotFound(LookupError):
    pass


@dataclass(frozen=True, slots=True)
class PluginEntry:
    kind: str
    id: str
    version: str
    license: str
    summary: str
    origin: str  # "entry_point", "bundled" or "user"
    location: str
    cls: type[Plugin]


@dataclass(frozen=True, slots=True)
class PluginProblem:
    kind: str
    location: str
    message: str


@dataclass
class Registry:
    entries: dict[tuple[str, str], PluginEntry] = field(default_factory=dict)
    problems: list[PluginProblem] = field(default_factory=list)

    def add(self, entry: PluginEntry) -> None:
        first = self.entries.get((entry.kind, entry.id))
        if first:
            msg = f"duplicate {entry.kind} id {entry.id!r}: already loaded from {first.location}; this copy is not loaded"
            self.problems.append(PluginProblem(entry.kind, entry.location, msg))
        else:
            self.entries[entry.kind, entry.id] = entry

    def list(self, kind: str | None = None) -> list[PluginEntry]:
        return sorted((e for e in self.entries.values() if kind in (None, e.kind)), key=lambda e: (e.kind, e.id))

    def get(self, kind: str, plugin_id: str) -> Any:
        try:
            return self.entries[kind, plugin_id].cls
        except KeyError:
            known = ", ".join(e.id for e in self.list(kind)) or "none"
            raise PluginNotFound(f"no {kind} plugin {plugin_id!r}; available: {known}") from None


def bundled_dir() -> Path:
    packaged = Path(__file__).parent.parent / "_bundled_plugins"
    return packaged if packaged.is_dir() else Path(__file__).parents[3] / "plugins"


def _check(cls: Any, kind: str) -> type[Plugin]:
    base = KINDS[kind]
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise TypeError(f"{getattr(cls, '__name__', cls)!r} must subclass {base.__name__}")
    if inspect.isabstract(cls):
        raise TypeError(f"{cls.__name__} is abstract; implement {', '.join(sorted(cls.__abstractmethods__))}")
    for attr in ("id", "version", "license"):
        if not isinstance(getattr(cls, attr, None), str):
            raise TypeError(f"{cls.__name__} must define the string {attr!r}")
    if cls.api_version != API_VERSION:
        raise TypeError(f"{cls.id} targets plugin API version {cls.api_version}; this StemSight supports {API_VERSION}")
    return cls


def _theme_class(folder: Path, manifest: dict[str, Any]) -> type[Plugin]:
    data = json.loads((folder / "theme.json").read_text("utf-8"))
    tokens = ThemeTokens(data["name"], data["colors"])
    attrs = {"id": manifest["id"], "version": manifest["version"], "license": manifest["license"], "tokens": lambda self: tokens}
    return type("DataTheme", (ThemePlugin,), attrs)


def load_folder(folder: Path, kind: str | None = None) -> tuple[type[Plugin], dict[str, Any]]:
    """Load the plugin in `folder`, whose parent folder names its kind."""
    folder = folder.resolve()
    kind = kind or folder.parent.name
    try:
        manifest = tomllib.loads((folder / "plugin.toml").read_text("utf-8"))["plugin"]
    except (tomllib.TOMLDecodeError, KeyError, UnicodeDecodeError) as e:
        raise ValueError(f"plugin.toml is not valid: {e}") from e
    if "class" not in manifest:
        if kind != "themes":
            raise ValueError("plugin.toml needs a class")
        return _check(_theme_class(folder, manifest), kind), manifest

    name = f"_stemsight_plugin_{kind}_{folder.name}_{hashlib.sha256(str(folder).encode()).hexdigest()[:8]}"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    cls = _check(getattr(module, manifest["class"]), kind)
    if cls.id != manifest.get("id"):
        raise ValueError(f"plugin.toml id {manifest.get('id')!r} does not match the class id {cls.id!r}")
    return cls, manifest


def _scan(reg: Registry, root: Path, origin: str) -> None:
    if not root.is_dir():
        return
    for kind_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        if kind_dir.name not in KINDS:
            msg = f"unknown plugin kind folder {kind_dir.name!r}; expected one of {', '.join(KINDS)}"
            reg.problems.append(PluginProblem(kind_dir.name, str(kind_dir), msg))
            continue
        for folder in sorted(p for p in kind_dir.iterdir() if (p / "plugin.toml").is_file()):
            try:
                cls, manifest = load_folder(folder, kind_dir.name)
            except Exception as e:  # a plugin may fail in any way; report it and go on
                reg.problems.append(PluginProblem(kind_dir.name, str(folder), f"{type(e).__name__}: {e}"))
                continue
            reg.add(PluginEntry(kind_dir.name, cls.id, cls.version, cls.license, manifest.get("summary", ""), origin, str(folder), cls))


def _scan_entry_points(reg: Registry) -> None:
    for kind in KINDS:
        for ep in installed_entry_points(group=f"stemsight.{kind}"):
            try:
                cls = _check(ep.load(), kind)
            except Exception as e:
                reg.problems.append(PluginProblem(kind, ep.value, f"{type(e).__name__}: {e}"))
                continue
            reg.add(PluginEntry(kind, cls.id, cls.version, cls.license, (cls.__doc__ or "").strip().split("\n")[0], "entry_point", ep.value, cls))


def discover(
    roots: Sequence[tuple[Path, str]] | None = None, entry_points: bool = True, user_dir: Path | None = USER_DIR
) -> Registry:
    """Entry points first, then bundled plugins, then the user's folder. Never a project bundle."""
    reg = Registry()
    if entry_points:
        _scan_entry_points(reg)
    if roots is None:
        roots = [(bundled_dir(), "bundled")] + ([(user_dir, "user")] if user_dir else [])
    for root, origin in roots:
        _scan(reg, Path(root), origin)
    return reg
