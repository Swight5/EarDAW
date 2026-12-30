"""revisions.jsonl tells how a project came to be. Playing it back gives exactly the events that the project holds."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


class HistoryError(ValueError):
    pass


def replay(revisions: Iterable[Mapping[str, Any]], until: int | None = None) -> dict[str, dict[str, Any]]:
    """The events alive after revision `until`, or after the last one, by id. Each also has its "track".

    Places on the beat grid are not part of the history, because they follow from the grid.
    """
    alive: dict[str, dict[str, Any]] = {}
    at = 0
    for r in revisions:
        if until is not None and r["to_revision"] > until:
            break
        if r["from_revision"] != at:
            raise HistoryError(f"revision {r['to_revision']} follows {r['from_revision']}, but the last one was {at}")
        at = r["to_revision"]
        for c in r["changes"]:
            target, after = c["target_id"], c["after"] or {}
            if c["op"] == "lock":
                for i in after.get("events", []):
                    alive[i]["status"] = "locked"
            elif not c["path"].endswith("/events"):
                continue
            elif c["op"] == "add":
                if target in alive:
                    raise HistoryError(f"revision {at} adds {target} twice")
                alive[target] = dict(after)
            elif target not in alive:
                raise HistoryError(f"revision {at} changes {target}, which does not exist")
            elif alive[target]["status"] == "locked":
                raise HistoryError(f"revision {at} changes {target} after it was locked")
            elif c["op"] == "update":
                alive[target].update(after)
            else:
                del alive[target]
    return alive
