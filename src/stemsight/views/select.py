"""Picks events out of a scene."""

from __future__ import annotations

from collections.abc import Collection

from stemsight.dsp.rhythm import grid_of
from stemsight.schema import Event, Scene


def bar_span(scene: Scene, bars: tuple[int, int]) -> tuple[float, float]:
    """Seconds from the start of the first bar to the end of the last."""
    grid = grid_of(scene)
    if grid is None:
        raise ValueError("this recording has no bars, because no steady beat was found")
    span = grid.bar_span(*bars)
    if span is None:
        raise ValueError(f"there are no bars {bars[0]}-{bars[1]}; the recording has bars {grid.bar_numbers[0]}-{grid.bar_numbers[-1]}")
    return span


def select(
    scene: Scene,
    tracks: Collection[str] | None = None,
    bars: tuple[int, int] | None = None,
    types: Collection[str] | None = None,
    min_confidence: float = 0.0,
) -> dict[str, list[Event]]:
    """Events by track. An event belongs to a bar when any part of it sounds there. Tracks without a match are left out."""
    start, end = bar_span(scene, bars) if bars else (0.0, float("inf"))
    chosen = [scene.track(name) for name in tracks] if tracks is not None else scene.tracks

    def fits(e: Event) -> bool:
        there = e.start_sec < end and max(e.end_sec, e.start_sec + 0.001) > start
        return there and e.confidence >= min_confidence and (types is None or e.type in types)

    found = {t.name: [e for e in t.events if fits(e)] for t in chosen}
    return {name: events for name, events in found.items() if events}
