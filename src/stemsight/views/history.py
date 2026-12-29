"""What changed in a project since a revision that the reader already knows, from revisions.jsonl."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from stemsight.project.revisions import replay

from .records import Record, Trust
from .text import pitch_name
from .untrusted import plain

MOST_IDS = 50


class RevisionRecord(Record):
    revision: int
    created_at: str
    status: str
    counts: dict[str, int]
    locked_events: int


class ChangeRecord(Record):
    revision: int
    op: str
    what: str  # a track, or a part of the project such as beat_grid
    track: str | None = None
    event_id: str | None = None
    start_sec: float | None = None
    before: str | None = None
    after: str | None = None
    content_trust: Trust | None = None
    replaced_by: list[str] | None = None
    reason: str


class Net(Record):
    """What a reader's own copy must gain, lose and look at again. The lists hold the first event IDs, the counts all."""

    added_count: int
    removed_count: int
    changed_count: int
    added: list[str]
    removed: list[str]
    changed: list[str]


class History(Record):
    from_revision: int
    to_revision: int
    total_revisions: int
    revisions: list[RevisionRecord]  # those that the listed changes belong to
    net: Net
    total_changes: int
    next_offset: int | None = None
    changes: list[ChangeRecord]


def _said(e: Mapping[str, Any] | None) -> str | None:
    """An event, or some fields of one, in a few words."""
    if e is None:
        return None
    match e.get("type"):
        case "note":
            return f"note {pitch_name(e['midi_pitch'])}"
        case "chord":
            return f"chord {plain(e['symbol'], 12)}"
        case "drum_hit":
            return f"{e['drum']} hit"
        case "sfx":
            return f"sound {plain(e['tags'][0]['label'], 60)}"
        case "speech":
            return f"speech '{plain(e['text'], 200)}'"
        case "unclassified":
            return "unexplained sound"
    return plain(", ".join(f"{k} {v:.4g}" if isinstance(v, float) and v != round(v, 1) else f"{k} {v}" for k, v in e.items()), 200)


def _change(revision: int, c: Mapping[str, Any]) -> ChangeRecord:
    before, after, path = c["before"], c["after"], c["path"].strip("/").split("/")
    event = path[-1] == "events"
    gone = c["op"] == "supersede"
    whole = (before if gone else after) or {}
    spoken = any("text" in (x or {}) or "words" in (x or {}) for x in (before, after))
    return ChangeRecord(
        revision=revision, op=c["op"], what=plain(path[1] if event else c["target_id"] or path[-1] or "project", 80), track=plain(path[1], 80) if event else None,
        event_id=c["target_id"] if event else None, start_sec=round(whole["start_sec"], 3) if "start_sec" in whole else None,
        before=_said(before), after=None if gone else _said(after), replaced_by=(after or {}).get("superseded_by") if gone else None,
        content_trust="untrusted" if spoken else None, reason=plain(c["reason"], 80),
    )  # fmt: skip


def history(revisions: Sequence[Mapping[str, Any]], since: int, limit: int = 100, offset: int = 0) -> History:
    """Everything after revision `since`, `limit` changes at a time. Locks are counted but not listed."""
    last = revisions[-1]["to_revision"] if revisions else 0
    if not 0 <= since <= last:
        raise ValueError(f"there is no revision {since}; this project has 0 to {last}")
    new = [r for r in revisions if r["to_revision"] > since]
    old, now = replay(revisions, since), replay(revisions)

    def content(e: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in e.items() if k != "status"}

    listed = [(r["to_revision"], c) for r in new for c in r["changes"] if c["op"] != "lock"]
    page = listed[offset : offset + limit]
    shown = {n for n, _ in page}
    if offset + limit >= len(listed):  # the last page also tells of revisions that only locked something
        shown |= {r["to_revision"] for r in new if not listed or r["to_revision"] > listed[-1][0]}
    added, removed = [i for i in now if i not in old], [i for i in old if i not in now]
    changed = [i for i in now if i in old and content(now[i]) != content(old[i])]
    return History(
        from_revision=since,
        to_revision=last,
        total_revisions=len(new),
        revisions=[
            RevisionRecord(
                revision=r["to_revision"], created_at=r["created_at"], status=r["refinement_status"],
                counts=dict(sorted(Counter(c["op"] for c in r["changes"] if c["op"] != "lock").items())),
                locked_events=sum(len((c["after"] or {}).get("events", [])) for c in r["changes"] if c["op"] == "lock"),
            )
            for r in new
            if r["to_revision"] in shown
        ],  # fmt: skip
        net=Net(
            added_count=len(added), removed_count=len(removed), changed_count=len(changed),
            added=added[:MOST_IDS], removed=removed[:MOST_IDS], changed=changed[:MOST_IDS],
        ),  # fmt: skip
        total_changes=len(listed),
        next_offset=offset + limit if offset + limit < len(listed) else None,
        changes=[_change(n, c) for n, c in page],
    )
