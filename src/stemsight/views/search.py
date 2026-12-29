"""Finds what somebody types in plain words: "snare hits in bar 12", "where they say hello", "kick bass masking".

This is a list of rules and no language model, so it needs no network and the same words always mean the same thing. Every
answer says how the question was understood, which matters most when nothing was found.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from stemsight.dsp.grid import grid_of
from stemsight.schema import (
    ChordEvent,
    CritiqueReport,
    DrumEvent,
    Finding,
    NoteEvent,
    Scene,
    SfxEvent,
    SpeechEvent,
)

from .query import Match, Query, chord_name, find
from .select import bar_span
from .text import clock, pitch_name
from .untrusted import plain

LONGEST = 300  # letters that are looked at
PLACE_SEC = 2.0
Kind = Literal["note", "chord", "drum_hit", "sfx", "speech", "unclassified", "finding", "section", "place"]


class Hit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Kind
    title: str
    detail: str = ""
    track: str | None = None  # the one to listen to
    tracks: list[str] = []
    start_sec: float
    end_sec: float
    bar: int | None = None
    confidence: float | None = None
    event_id: str | None = None
    finding_id: str | None = None
    content_trust: Literal["untrusted"] | None = None


class Found(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    understood: str
    total: int
    hits: list[Hit]


_DRUMS = {
    "kick": "kick", "kicks": "kick", "bass drum": "kick", "snare": "snare", "snares": "snare", "clap": "snare", "claps": "snare",
    "hihat": "hihat", "hihats": "hihat", "hi hat": "hihat", "hi hats": "hihat", "hat": "hihat", "hats": "hihat",
    "tom": "tom", "toms": "tom", "cymbal": "cymbal", "cymbals": "cymbal", "crash": "cymbal", "ride": "cymbal",
}  # fmt: skip
_CHECKS = {
    "masking": r"mask(ing|ed|s)?|clash(es|ing)?|mud(dy)?", "clipping": r"clip(ping|ped|s)?|distort(ion|ed)", "true_peak": r"(true )?peaks?|overs?",
    "hum": r"hum|buzz", "phase": r"phase|mono compatib\w+|cancel\w*", "tempo_drift": r"(tempo )?drift\w*|timing", "buried_vocals": r"buried( vocals?)?|quiet vocals?",
}  # fmt: skip
_TRACKS = {
    "drums": "drums", "bass": "bass", "chords": "chords_harmony", "harmony": "chords_harmony", "melody": "melody_lead", "lead": "melody_lead",
    "vocals": "vocals", "vocal": "vocals", "voice": "vocals", "singer": "vocals", "effects": "sfx_foley", "foley": "sfx_foley", "residual": "residual",
}  # fmt: skip
_SECTIONS = "intro|verse|pre chorus|chorus|bridge|breakdown|drop|solo|outro|silence"
_FILLER = set("a all and any are at by can do does every find for from go hear hits hit i in is it jump listen look me of on please point show some somebody someone that the there they to track what when where which with you".split())
_NOTE = r"([a-g])([#b♯♭]?)(-?\d)"
_SAYS = r"(?:say|says|said|saying|sing|sings|sang|singing|shout\w*|whisper\w*|mention\w*|hear the words?|the words?|words?|lyrics?)"


def _midi(m: re.Match[str], at: int) -> int:
    step = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[m[at].lower()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m[at + 1], 0)
    return 12 * (int(m[at + 2]) + 1) + step


@dataclass
class _Asked:
    """What is left of the question, and what was already understood."""

    text: str
    bars: tuple[int, int] | None = None
    after: float = 0.0
    before: float = float("inf")
    least: float = 0.0
    most: float = 1.0

    def take(self, pattern: str) -> re.Match[str] | None:
        """The first match, which is then cut out."""
        m = re.search(rf"(?<!\w)(?:{pattern})(?!\w)", self.text, re.IGNORECASE)
        if m:
            self.text = " ".join((self.text[: m.start()] + " " + self.text[m.end() :]).split())
        return m

    @property
    def words(self) -> list[str]:
        return [w for w in re.findall(r"[^\W_]+(?:'[^\W_]+)?", self.text.lower()) if w not in _FILLER]

    @property
    def limits(self) -> str:
        out = []
        if self.bars:
            out.append(f"in bar {self.bars[0]}" if self.bars[0] == self.bars[1] else f"in bars {self.bars[0]}-{self.bars[1]}")
        out += [f"after {clock(self.after)}"] if self.after else []
        out += [f"before {clock(self.before)}"] if self.before < float("inf") else []
        out += [f"at least {self.least:.0%} sure"] if self.least else []
        out += [f"less than {self.most:.0%} sure"] if self.most < 1 else []
        return "".join(f" {x}" for x in out)


_TIME = r"(?:(\d{1,3}):(\d{1,2}(?:\.\d+)?)|(\d{1,6}(?:\.\d+)?) ?s(?:ec(?:onds?)?)?)"


def _seconds(m: re.Match[str], at: int = 1) -> float:
    return int(m[at]) * 60 + float(m[at + 1]) if m[at] else float(m[at + 2])


def _limits(a: _Asked) -> None:
    if m := a.take(r"(?:in |on |at |go to )?bars? (\d{1,6})(?: ?(?:-|–|to|and|until|through) ?(?:bar )?(\d{1,6}))?"):
        a.bars = (int(m[1]), int(m[2] or m[1]))
    if m := a.take(rf"(?:after|from|since) {_TIME}"):
        a.after = _seconds(m)
    if m := a.take(rf"(?:before|until|up to) {_TIME}"):
        a.before = _seconds(m)
    if m := a.take(r"(?:over|above|more than|at least) (\d{1,3}) ?(?:%|percent)(?: sure| certain| confiden\w+)?"):
        a.least = min(1.0, int(m[1]) / 100)
    if a.take(r"uncertain|unsure|doubtful|low[- ]confidence|not sure"):
        a.most = 0.5


def _of_event(scene: Scene, m: Match) -> Hit:
    e, grid = m.event, grid_of(scene)
    start, end, detail, trust = e.start_sec, e.end_sec, "", None
    if isinstance(e, SpeechEvent):
        title, trust = f"“{plain(e.text, 120)}”", "untrusted"
        if m.words:
            said = e.words[slice(*m.words)]
            start, end = said[0].start_sec, max(w.end_sec for w in said)
            title, detail = f"“{plain(' '.join(w.text for w in said), 120)}”", plain(e.text, 120)
    elif isinstance(e, NoteEvent):
        title, detail = pitch_name(e.midi_pitch), f"velocity {e.velocity}"
    elif isinstance(e, ChordEvent):
        title = plain(e.symbol, 12)
    elif isinstance(e, DrumEvent):
        title, detail = {"hihat": "hi-hat"}.get(e.drum, e.drum), f"velocity {e.velocity}"
    elif isinstance(e, SfxEvent):
        title, detail = plain(e.tags[0].label, 60), f"{e.level_dbfs:.0f} dBFS"
    else:
        title, detail = "Unexplained sound", f"{e.level_dbfs:.0f} dBFS"
    return Hit(
        kind=e.type, title=title, detail=detail, track=m.track, tracks=[m.track], start_sec=round(start, 4), end_sec=round(max(end, start + 0.02), 4),
        bar=grid.bar_of(round(start * scene.meta.sample_rate)) if grid else None, confidence=round(e.confidence, 3), event_id=e.id, content_trust=trust,
    )  # fmt: skip


def _of_finding(f: Finding) -> Hit:
    names = [plain(t, 64) for t in f.tracks]
    return Hit(
        kind="finding", title=f.check.replace("_", " "), detail=plain(f.summary, 200), track=names[0] if names else None, tracks=names,
        start_sec=round(f.start_sec, 4), end_sec=round(max(f.end_sec, f.start_sec + 0.05), 4), bar=f.bar_start, confidence=f.confidence, finding_id=plain(f.id, 80),
    )  # fmt: skip


Answer = tuple[str, list[Hit]]


def _events(scene: Scene, a: _Asked, what: str, q: Query) -> Answer:
    found = find(scene, replace(q, bars=a.bars, min_confidence=max(q.min_confidence, a.least)))
    hits = [_of_event(scene, m) for m in found if a.most == 1.0 or m.event.confidence < a.most]
    return what + a.limits, [h for h in hits if h.start_sec < a.before and h.end_sec > a.after]


def _findings(report: CritiqueReport | None, a: _Asked, what: str, fits: Callable[[Finding], bool]) -> Answer:
    if report is None:
        return f"{what}: the mix has not been checked yet", []

    def there(f: Finding) -> bool:
        if a.bars and (f.bar_start is None or f.bar_end is None or f.bar_start > a.bars[1] or f.bar_end < a.bars[0]):
            return False
        return f.start_sec < a.before and f.end_sec > a.after and a.least <= f.confidence and (a.most == 1 or f.confidence < a.most)

    return what + a.limits, [_of_finding(f) for f in report.findings if fits(f) and there(f)]


def _track(scene: Scene, a: _Asked) -> str | None:
    for word, name in _TRACKS.items():
        if any(t.name == name for t in scene.tracks) and a.take(rf"(?:on |in |of )?(?:the )?{word}(?: track| stem)?"):
            return name
    return next((t.name for t in scene.tracks if a.take(re.escape(t.name))), None)


def _interpretations(scene: Scene, report: CritiqueReport | None, a: _Asked) -> Iterator[Answer]:
    """What the question may mean, the most likely first. The first one that knows its words is taken."""
    whole = a.text
    if re.fullmatch(rf"(?:(?:go|jump) to |at )?{_TIME}", whole):
        yield _place(scene, a)
        return
    if m := a.take(r"[\"“”„](.+?)[\"“”]") or a.take(rf"(?:where|when|find)?.*?\b{_SAYS}\b[ :]+(.+)"):
        words = m[1].strip(" ?.!\"“”")
        yield _events(scene, a, f"the words “{plain(words, 100)}”", Query(text=words))
        return
    if a.take(rf"{_SAYS}|speech|spoken|transcript|dictation|talking"):
        yield _events(scene, a, "everything that is said or sung", Query(type="speech"))
        return

    for check, pattern in _CHECKS.items():
        if a.take(pattern):
            yield _findings(report, a, f"mix faults: {check.replace('_', ' ')}", lambda f, check=check: f.check == check)
            return
    if m := a.take(r"(?:mix )?(problems?|issues?|faults?|findings?|errors?|warnings?|critique)"):
        level = {"error": ("error",), "warning": ("warning",)}.get(m[1].lower().rstrip("s"), ("info", "warning", "error"))
        yield _findings(report, a, "mix faults" if len(level) == 3 else f"mix faults that are {level[0]}s", lambda f: f.severity in level)
        return
    if a.take(r"unclassified|unexplained|unknown|unidentified|mystery") or (a.take("residual") and not a.words):
        yield _events(scene, a, "sounds that nothing explains", Query(type="unclassified"))
        return

    text = a.text.replace("-", " ")
    for name in sorted(_DRUMS, key=len, reverse=True):
        if re.search(rf"\b{name}\b", text, re.IGNORECASE):
            drum: Any = _DRUMS[name]
            yield _events(scene, a, f"{drum} hits", Query(drum=drum))
            return

    if m := a.take(rf"(above|over|higher than|below|under|lower than) {_NOTE}"):
        high, pitch, track = m[1].lower() in ("above", "over", "higher than"), _midi(m, 2), _track(scene, a)
        span: dict[str, Any] = {"pitch_min": min(127, max(0, pitch + 1))} if high else {"pitch_max": min(127, max(0, pitch - 1))}
        yield _events(scene, a, f"notes {'above' if high else 'below'} {m[2].upper()}{m[3]}{m[4]}" + (f" on {track}" if track else ""), Query(track=track, **span))
        return
    if a.take(r"notes?|pitch(?:es)?|midi"):
        m, track = a.take(_NOTE), _track(scene, a)
        one: dict[str, Any] = {"pitch_min": min(127, max(0, _midi(m, 1))), "pitch_max": min(127, max(0, _midi(m, 1)))} if m else {}
        yield _events(scene, a, (f"the note {m[0].upper()}" if m else "notes") + (f" on {track}" if track else ""), Query(type="note", track=track, **one))
        return

    said_chord = a.take(r"chords?|harmony") is not None
    rest = " ".join(w for w in a.text.split() if w.lower().strip("?") not in _FILLER - {"a"}).strip(" ?")
    name = chord_name(rest) if rest and (said_chord or len(rest) > 1) and (said_chord or rest[0].isupper() or " " in rest or not rest.isalpha()) else None
    if name:
        yield _events(scene, a, f"the chord {name}", Query(chord=name))
        return
    if said_chord:
        yield _events(scene, a, "chords", Query(type="chord"))
        return
    if m := a.take(rf"({_SECTIONS})s?(?: (\d{{1,3}}))?"):
        label = m[1].lower().replace(" ", "_")
        there = [s for s in scene.timeline_sections if s.label == label and s.start_sec < a.before and s.end_sec > a.after]
        there = [there[int(m[2]) - 1]] if m[2] and 0 < int(m[2]) <= len(there) else [] if m[2] else there
        yield f"sections: {plain(m[0], 40)}" + a.limits, [
            Hit(kind="section", title=label.replace("_", " "), detail=f"part {plain(s.group, 8)}", start_sec=s.start_sec, end_sec=s.end_sec, bar=s.bar_start, confidence=s.confidence)
            for s in there
        ]
        return
    if a.take(r"drum(?: hits?)?s?|percussion|beats?"):
        yield _events(scene, a, "drum hits", Query(type="drum_hit"))
        return
    if a.take(r"sfx|sounds?(?: effects?)?|effects?|foley") and not a.words:
        yield _events(scene, a, "sound effects", Query(type="sfx"))
        return
    if not a.words:
        a.text = whole
        yield _place(scene, a)
        return

    # nothing on the list, so it can only be the name of a sound, something that was said, or a track
    for tag in (" ".join(a.words), *a.words):
        yield _events(scene, a, f"sounds called “{plain(tag, 100)}”", Query(tag=tag))
    yield _events(scene, a, f"the words “{plain(' '.join(a.words), 100)}”", Query(text=" ".join(a.words)))
    if track := _track(scene, a):
        yield _events(scene, a, f"everything on {track}", Query(track=track))


def _place(scene: Scene, a: _Asked) -> Answer:
    """No event was asked for, only where to go."""
    if a.bars:
        start, end = bar_span(scene, a.bars)
        name = f"Bar {a.bars[0]}" if a.bars[0] == a.bars[1] else f"Bars {a.bars[0]}-{a.bars[1]}"
        return name.lower(), [Hit(kind="place", title=name, detail=clock(start), start_sec=round(start, 4), end_sec=round(end, 4), bar=a.bars[0])]
    if m := a.take(rf"(?:(?:go|jump) to |at )?{_TIME}"):
        at = _seconds(m)
        if at < scene.meta.duration_sec:
            return f"the time {clock(at)}", [Hit(kind="place", title=clock(at, 2), start_sec=at, end_sec=min(scene.meta.duration_sec, at + PLACE_SEC))]
        return f"the time {clock(at)}, which is after the end", []
    return "nothing yet; try “snare hits in bar 2”, “where they say hello” or “chords Em”", []


def search(scene: Scene, report: CritiqueReport | None, text: str, limit: int = 200) -> Found:
    """What `text` asks for, first to last. Never raises because of what somebody typed."""
    query = plain(text, LONGEST).replace("'", "'").replace("’", "'")
    asked = _Asked(query.replace("' ", " ").strip())
    if query.count("'") >= 2 and (m := re.search(r"(?<!\w)'(.+?)'(?!\w)", query)):  # `plain` turns "these" into 'these'
        asked.text = f"{query[: m.start()]}\"{m[1]}\"{query[m.end() :]}"
    first: Answer | None = None
    try:
        _limits(asked)
        for understood, hits in _interpretations(scene, report, asked):
            first = first or (understood, hits)
            if hits:
                first = understood, hits
                break
    except ValueError as e:  # such as a bar that does not exist
        first = f"{plain(query, 60)}: {plain(str(e), 200)}", []
    understood, hits = first or ("nothing", [])
    if not hits and not (first and ":" in understood) and asked.words and understood.startswith("sounds called"):
        understood = f"“{plain(' '.join(asked.words), 100)}” as a sound, in the words, or as a track" + asked.limits
    return Found(query=query, understood=understood[:390], total=len(hits), hits=hits[:limit])
