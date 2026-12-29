"""What changed in a project since a revision that the reader already knows, from revisions.jsonl."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from stemsight.project.revisions import HistoryError, replay

from .records import Record, Trust
from .text import pitch_name
from .tokens import cost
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
            return f"{plain(e['drum'], 12)} hit"
        case "sfx":
            return f"sound {plain(e['tags'][0]['label'], 60)}"
        case "speech":
            return f"speech '{plain(e['text'], 200)}'"
        case "unclassified":
            return "unexplained sound"
    return plain(", ".join(f"{k} {v:.4g}" if isinstance(v, float) and v != round(v, 1) else f"{k} {v}" for k, v in e.items()), 200)


def _id(text: str) -> str:
    return plain(text, 80)


def _change(revision: int, c: Mapping[str, Any]) -> ChangeRecord:
    before, after, path = c["before"], c["after"], c["path"].strip("/").split("/")
    event = path[-1] == "events"
    gone = c["op"] == "supersede"
    whole = (before if gone else after) or {}
    spoken = any("text" in (x or {}) or "words" in (x or {}) for x in (before, after))
    return ChangeRecord(
        revision=revision, op=plain(c["op"], 20), what=_id(path[1] if event else c["target_id"] or path[-1] or "project"), track=_id(path[1]) if event else None,
        event_id=_id(c["target_id"]) if event else None, start_sec=round(whole["start_sec"], 3) if "start_sec" in whole else None,
        before=_said(before), after=None if gone else _said(after),
        replaced_by=[_id(i) for i in (after or {}).get("superseded_by") or []][:MOST_IDS] if gone else None,
        content_trust="untrusted" if spoken else None, reason=plain(c["reason"], 80),
    )  # fmt: skip


def _revision(r: Mapping[str, Any]) -> RevisionRecord:
    return RevisionRecord(
        revision=r["to_revision"], created_at=plain(r["created_at"], 40), status=plain(r["refinement_status"], 20),
        counts=dict(sorted(Counter(plain(c["op"], 20) for c in r["changes"] if c["op"] != "lock").items())),
        locked_events=sum(len((c["after"] or {}).get("events", [])) for c in r["changes"] if c["op"] == "lock"),
    )  # fmt: skip


def history(revisions: Sequence[Mapping[str, Any]], since: int, limit: int = 100, offset: int = 0, room: float = float("inf")) -> History:
    """Everything after revision `since`: `limit` changes at a time, or fewer when they would take more than `room` tokens.

    Locks are counted but not listed. The file may come from a stranger, so whatever it says is made harmless, and what makes
    no sense is an error.
    """
    try:
        return _history(revisions, since, limit, offset, room)
    except (TypeError, KeyError, IndexError, AttributeError) as e:
        raise HistoryError(f"the history of this project is damaged ({type(e).__name__})") from e


def _history(revisions: Sequence[Mapping[str, Any]], since: int, limit: int, offset: int, room: float) -> History:
    last = revisions[-1]["to_revision"] if revisions else 0
    if not 0 <= since <= last:
        raise ValueError(f"there is no revision {since}; this project has 0 to {last}")
    new = [r for r in revisions if r["to_revision"] > since]
    old, now = replay(revisions, since), replay(revisions)

    def content(e: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in e.items() if k != "status"}

    added, removed = [i for i in now if i not in old], [i for i in old if i not in now]
    changed = [i for i in now if i in old and content(now[i]) != content(old[i])]
    net = Net(
        added_count=len(added), removed_count=len(removed), changed_count=len(changed),
        added=[_id(i) for i in added[:MOST_IDS]], removed=[_id(i) for i in removed[:MOST_IDS]], changed=[_id(i) for i in changed[:MOST_IDS]],
    )  # fmt: skip
    room -= cost(net.model_dump_json())

    listed = [(r, c) for r in new for c in r["changes"] if c["op"] != "lock"]
    changes: list[ChangeRecord] = []
    shown: dict[int, RevisionRecord] = {}
    for r, c in listed[offset : offset + limit]:
        change, n = _change(r["to_revision"], c), r["to_revision"]
        revision = None if n in shown else _revision(r)
        room -= cost(change.model_dump_json(exclude_none=True)) + (cost(revision.model_dump_json()) if revision else 0)
        if room < 0 and changes:
            break
        changes.append(change)
        if revision:
            shown[n] = revision
    end = offset + len(changes)
    if end >= len(listed):  # the last page also tells of revisions that only locked something, the latest ones if there are many
        for r in reversed([r for r in new if not listed or r["to_revision"] > listed[-1][0]["to_revision"]]):
            revision = _revision(r)
            room -= cost(revision.model_dump_json())
            if room < 0:
                break
            shown[revision.revision] = revision
    return History(
        from_revision=since, to_revision=last, total_revisions=len(new), revisions=[shown[n] for n in sorted(shown)], net=net,
        total_changes=len(listed), next_offset=end if end < len(listed) and limit else None, changes=changes,
    )  # fmt: skip
