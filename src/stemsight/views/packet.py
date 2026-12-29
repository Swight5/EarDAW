"""As much about a recording as fits into a given number of tokens, the most important things first."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from stemsight.schema import CritiqueReport, Scene, SpeechEvent

from .text import _place, bars_of, clock, headline, track_table
from .tokens import cost, estimate
from .untrusted import CLOSE, NOTICE, OPEN, plain

LEAST = 400
WORDS = 50  # of a long speech in one line


class Shown(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shown: int
    total: int


class Packet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str
    revision_id: int
    max_tokens: int
    estimated_tokens: int
    included: dict[str, Shown]
    left_out: list[str]
    text: str


@dataclass
class _Part:
    """A chapter of the packet. `share` is how much of the budget it may take before the others had their turn."""

    key: str
    title: str
    items: list[str]
    share: float
    missing: Callable[[int], str]  # what to say when only so many of the items fit
    before: str = ""
    after: str = ""
    shown: int = 0
    prices: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.prices = [cost(f"{i}\n") for i in self.items]
        self.frame = cost("\n".join(["", f"## {self.title}", *filter(None, (self.before, self.after)), ""]))

    @property
    def price(self) -> float:
        return self.frame + sum(self.prices[: self.shown]) if self.shown else 0.0

    def grow(self, room: float) -> float:
        """Take as many further items as fit in `room`. Returns what they cost."""
        before = self.price
        while self.shown < len(self.items) and self.prices[self.shown] + (0 if self.shown else self.frame) + self.price - before <= room:
            self.shown += 1
        return self.price - before

    def lines(self) -> list[str]:
        return ["", f"## {self.title}", *filter(None, [self.before]), *self.items[: self.shown], *filter(None, [self.after])] if self.shown else []


def _speech(scene: Scene) -> list[str]:
    out = []
    said = [(t.name, e) for t in scene.tracks for e in t.events if isinstance(e, SpeechEvent)]
    for track, e in sorted(said, key=lambda x: x[1].start_sample):
        words = [(w.start_sec, w.text) for w in e.words] or [(e.start_sec, w) for w in e.text.split()]
        how = f"{track}, {e.voice_mode}" if e.voice_mode != "unknown" else track
        out += [f'{clock(words[i][0])} {how}: "{plain(" ".join(w for _, w in words[i : i + WORDS]), 1000)}"' for i in range(0, len(words), WORDS)]
    return out


def _faults(report: CritiqueReport | None) -> list[str]:
    if report is None:
        return ["The mix has not been checked yet; critique_audio does it."]
    return [f"- {f.severity.upper()} {f.check.replace('_', ' ')}, {_place(f)}: {plain(f.summary, 300)}{'. ' + plain(f.suggestion, 200) if f.suggestion else ''}" for f in report.findings] or ["None found."]


def _parts(scene: Scene, report: CritiqueReport | None) -> list[_Part]:
    table = track_table(scene).splitlines()
    bars = bars_of(scene)
    named, unexplained = [x for b in bars for x in b.named], [x for b in bars for x in b.unexplained]
    speech, faults, blocks = _speech(scene), _faults(report), ["\n".join(b.lines) for b in bars]
    unit = "bars" if scene.beat_grid else "stretches of 4 s"

    def rest(name: str, total: int, tool: str) -> Callable[[int], str]:
        return lambda n: f"{name}: {total - n} of {total} left out; {tool}"

    def later(n: int) -> str:
        ask = f"inspect_track with bar_start={bars[n].number}" if scene.beat_grid else "inspect_track"
        return f"{unit} {bars[n].number} to {bars[-1].number}; {ask}"

    parts = [
        _Part("tracks", "Tracks", table, 1.0, rest("tracks", len(table), "get_scene_overview"), "```", "```"),
        _Part("faults", "Mix faults", faults, 0.2, rest("mix faults", len(faults), "critique_audio")),
        _Part("unexplained", "Sounds that nothing explains", unexplained, 0.1, rest("unexplained sounds", len(unexplained), "query_events with type=unclassified"), "```", "```"),
        _Part("speech", "Overheard words", speech, 0.3, rest("lines of speech", len(speech), "query_events with type=speech"), OPEN, CLOSE),
        _Part("sounds", "Other sounds", named, 0.1, rest("other sounds", len(named), "query_events with type=sfx"), "```", "```"),
        _Part("bars", "Bar by bar", blocks, 1.0, later, "```", "```"),
    ]
    return [p for p in parts if p.items]


def context_packet(scene: Scene, report: CritiqueReport | None, max_tokens: int) -> Packet:
    """A Markdown text of at most `max_tokens`, by the estimate in `tokens`. The same input gives the same text."""
    if max_tokens < LEAST:
        raise ValueError(f"max_tokens must be at least {LEAST}")
    meta = scene.meta
    head = [f"# Recording {scene.project_id}, {clock(meta.duration_sec)} long", headline(scene), NOTICE]
    parts = _parts(scene, report)
    room = max_tokens - cost("\n".join(head)) - 1
    if sum(p.frame + sum(p.prices) for p in parts) > room:
        room -= cost("\n\n## Left out\n") + sum(cost(f"- {p.missing(0)}\n") + 5 for p in parts)
    for shares in (True, False):  # first everybody's share, then whatever is left in order of importance
        for p in parts:
            room -= p.grow(min(room, p.share * max_tokens - p.price) if shares else room)

    def text() -> tuple[str, list[str]]:
        missing = [p.missing(p.shown) for p in parts if p.shown < len(p.items)]
        end = ["", "## Left out", *(f"- {m}" for m in missing)] if missing else []
        return "\n".join([*head, *(line for p in parts for line in p.lines()), *end]), missing

    out, missing = text()
    while estimate(out) > max_tokens and any(p.shown for p in parts):  # cannot happen by the sums above, but must never
        next(p for p in reversed(parts) if p.shown).shown -= 1
        out, missing = text()
    return Packet(
        project_id=scene.project_id, revision_id=meta.revision_id, max_tokens=max_tokens, estimated_tokens=estimate(out),
        included={p.key: Shown(shown=p.shown, total=len(p.items)) for p in parts}, left_out=missing, text=out,
    )  # fmt: skip
