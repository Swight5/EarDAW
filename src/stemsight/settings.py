"""The user's own settings. Reading them never creates the file, and any mistake in it is an error rather than a guess."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


class SettingsError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Settings:
    microphone_allowed: bool = False
    max_minutes: float = 30
    input: str | None = None  # name of the input device; the system's default otherwise
    wake_phrase: str = "hey stemsight"


TEMPLATE = """# StemSight settings

[microphone]
# Nothing, agents included, can start the microphone while this is false.
allowed = false
"""


def settings_path() -> Path:
    if custom := os.environ.get("STEMSIGHT_CONFIG"):
        return Path(custom)
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "stemsight" / "config.toml"


def _check(path: Path, name: str, value: Any, good: bool, wanted: str) -> Any:
    if not good:
        raise SettingsError(f"{path}: {name} must be {wanted}, not {value!r}")
    return value


def _parse(path: Path, text: str) -> Settings:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise SettingsError(f"{path}: {e}") from e
    mic = _check(path, "microphone", data.get("microphone", {}), isinstance(data.get("microphone", {}), dict), "a section, [microphone]")
    known = {"microphone": data, "wake_phrase": data, "allowed": mic, "max_minutes": mic, "input": mic}
    for name in [k for k in data if known.get(k) is not data] + [k for k in mic if known.get(k) is not mic]:
        raise SettingsError(f"{path}: there is no setting called {name}")
    out = Settings()
    if "allowed" in mic:
        out = replace(out, microphone_allowed=_check(path, "allowed", mic["allowed"], isinstance(mic["allowed"], bool), "true or false"))
    if "max_minutes" in mic:
        v = mic["max_minutes"]
        out = replace(out, max_minutes=_check(path, "max_minutes", v, isinstance(v, int | float) and not isinstance(v, bool) and 0 < v < 1e6, "a number above 0"))
    if "input" in mic:
        out = replace(out, input=_check(path, "input", mic["input"], isinstance(mic["input"], str), "the name of a device in quotes"))
    if "wake_phrase" in data:
        v = data["wake_phrase"]
        out = replace(out, wake_phrase=_check(path, "wake_phrase", v, isinstance(v, str) and bool(v.strip()), "words in quotes"))
    return out


def load() -> Settings:
    path = settings_path()
    try:
        text = path.read_text("utf-8")
    except FileNotFoundError:
        return Settings()
    except (OSError, UnicodeDecodeError) as e:
        raise SettingsError(f"{path} cannot be read: {e}") from e
    return _parse(path, text)


def allow_microphone() -> Path:
    """Remember the user's permission. Only call this after a person said yes. The rest of the file stays as it is."""
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text("utf-8") if path.exists() else TEMPLATE
    before = _parse(path, text)
    new, found = re.subn(r"(?m)^(\s*allowed\s*=\s*)(true|false)", r"\g<1>true", text, count=1)
    if not found:
        new, found = re.subn(r"(?m)^(\s*\[microphone\][^\n]*)$", r"\g<1>\nallowed = true", text, count=1)
    if not found:
        new = f"{text.rstrip()}\n\n[microphone]\nallowed = true\n".lstrip()
    if _parse(path, new) != replace(before, microphone_allowed=True):
        raise SettingsError(f"{path} could not be changed safely; set allowed = true under [microphone] yourself")
    part = path.with_name(path.name + ".part")
    part.touch(0o600)
    part.write_text(new, "utf-8")
    os.replace(part, path)
    return path
