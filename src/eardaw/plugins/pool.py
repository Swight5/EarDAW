"""Opens plugins and closes them again. A live session keeps them open instead, because loading a network takes longer than using it."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

from .base import Plugin, PluginContext

P = TypeVar("P", bound=Plugin)
T = TypeVar("T")


class Pool:
    def __init__(self, keep: bool = False):
        self.keep = keep
        self._open: dict[tuple[type[Plugin], str], Plugin] = {}
        self._values: dict[Hashable, Any] = {}

    @contextmanager
    def use(self, cls: type[P], ctx: PluginContext, problem: Callable[[str], None] = lambda text: None) -> Iterator[P]:
        """An open plugin. One that fails is closed at once, so that the next use starts fresh."""
        key = (cls, ctx.device)
        plugin: Any = self._open.pop(key, None)
        try:
            if plugin is None:
                plugin = cls()
                plugin.open(ctx)
            yield plugin
        except BaseException:
            _close(plugin, problem)
            raise
        if self.keep:
            self._open[key] = plugin
        else:
            _close(plugin, problem)

    def value(self, key: Hashable, make: Callable[[], T]) -> T:
        """Anything else that is worth keeping, such as a network that is not a plugin."""
        if key not in self._values:
            made = make()
            if not self.keep:
                return made
            self._values[key] = made
        return self._values[key]

    def close(self) -> list[str]:
        """Close everything and return what went wrong."""
        problems: list[str] = []
        while self._open:
            _close(self._open.popitem()[1], problems.append)
        self._values.clear()
        return problems


def _close(plugin: Plugin | None, problem: Callable[[str], None]) -> None:
    if plugin is not None:
        try:
            plugin.close()
        except Exception as e:  # third-party code may fail in any way
            problem(f"{plugin.id}: {type(e).__name__}: {e}")
