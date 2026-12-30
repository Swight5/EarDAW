"""A project that is still being recorded.

On disk it is an ordinary project from the first moment, and any program may read it at any time. That works without locks,
because audio files only ever grow at their ends and `scene.json` is swapped in whole:

- `original.wav` holds everything heard so far.
- Every stem and the residual reach up to `locked_until_sample`. After it, nothing is separated yet, so all sound there counts
  as residual, and `ProjectReader` reads it that way. The parts therefore add up to the original at every moment.
- `revisions.jsonl` gets a line for each step before the step shows in `scene.json`.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

import eardaw
from eardaw.audit.residual import TOLERANCE, compute_residual, null_test
from eardaw.dsp.grid import BeatGrid
from eardaw.dsp.harmony import key_of
from eardaw.dsp.onsets import HOP_SEC, flux, pick_peaks, resample
from eardaw.dsp.rhythm import BeatTrack, build_grid, regular_beats
from eardaw.engine.offline import ORDER
from eardaw.engine.speech import retell
from eardaw.schema import (
    CaptureSource,
    Component,
    Diagnostic,
    Event,
    Key,
    Meta,
    NullTestResult,
    Provenance,
    ResidualAudit,
    ResidualRegion,
    Scene,
    Section,
    SpeechEvent,
    StemMethod,
    Track,
    TrackAudit,
    UnclassifiedEvent,
    check_contract,
    event_id,
)

from .capture import Spool
from .reconcile import WORTH_SEC, Placed, Verdict, continue_events, judge_drafts

EDGE_SEC = 0.5  # what starts this close to the end of a window is cut off, so the next window decides about it
SEAM_SEC = 0.02
LOOK_BACK_SEC = 2.0  # settled events this close to a cut may continue in the next window
Status = Literal["draft", "refining", "locked"]


@dataclass
class Window:
    """What Pass B found in one stretch. Times and samples count from the start of the window."""

    start: int  # sample of the recording
    mix: np.ndarray  # (channels, frames)
    lanes: Mapping[str, tuple[Any, StemMethod, np.ndarray]]  # role, method, audio
    events: Mapping[str, Sequence[Event]]
    audit: ResidualAudit
    settle: tuple[int, int]  # samples of the recording that this window decides about for good
    last: bool = False
    beats: np.ndarray = field(default_factory=lambda: np.zeros(0))
    downbeats: np.ndarray = field(default_factory=lambda: np.zeros(0))
    beat_confidence: float = 0.0
    chroma: np.ndarray = field(default_factory=lambda: np.zeros((0, 12)))  # evenly spaced over the window
    transcribed: bool = False
    diagnostics: Sequence[Diagnostic] = ()
    components: Sequence[Component] = ()


@dataclass
class _Lane:
    role: Any
    method: StemMethod
    spool: Spool
    tail: np.ndarray  # how the last window went on after its cut, for a seam without a click


@dataclass
class _Sums:
    """Shares of the energy, added up window by window."""

    energy: float = 0.0
    projection: float = 0.0
    explained: float = 0.0
    leaked: float = 0.0


def _dump(track: str, e: Event) -> dict[str, Any]:
    return {"track": track, **e.model_dump(mode="json", exclude={"position"})}


def _shift(e: Event, by: int, sr: int) -> Event:
    def moved(x: Any) -> dict[str, Any]:
        a, b = x.start_sample + by, x.end_sample + by
        return {"start_sample": a, "end_sample": b, "start_sec": a / sr, "end_sec": b / sr}

    more = {"words": [w.model_copy(update=moved(w)) for w in e.words]} if isinstance(e, SpeechEvent) else {}
    return e.model_copy(update={**moved(e), **more, "position": None})


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class LiveScene:
    """Every method may be called from any thread."""

    def __init__(self, root: Path, original: Spool, source: CaptureSource, project_id: str, quality: Literal["fast", "deep"], device: Any = "cpu"):
        self.root, self.original, self.source, self.project_id = root, original, source, project_id
        self.quality: Literal["fast", "deep"] = quality
        self.device, self.sr = device, original.sample_rate
        self.revision = self.locked = self.judged = 0  # `judged`: Pass B has decided about every event that starts before it
        self.status: Status = "draft"
        self.events: dict[str, Placed] = {}
        self.lanes: dict[str, _Lane] = {}
        self.diagnostics: list[Diagnostic] = []
        self.components: list[Component] = []
        self.regions: list[ResidualRegion] = []
        self.grid: BeatGrid | None = None
        self.draft_bpm: tuple[float, float] | None = None  # Pass A's guess and its confidence, until there is a grid
        self.key: Key | None = None
        self.more: dict[str, Any] = {}  # facts that need the whole recording, filled in at the end
        self.created = now()
        self._residual: Spool | None = None
        self._sums: dict[str, _Sums] = {}
        self._mix_energy = 0.0
        self._heard_energy, self._loudest, self._measured = 0.0, 0.0, 0
        self._peak_error = 0.0
        self._loudest_residual = 0.0
        self._beats: list[np.ndarray] = []
        self._downbeats: list[np.ndarray] = []
        self._beat_confidence: list[tuple[float, int]] = []
        self._chroma = np.zeros((0, 12))
        self._used: set[str] = set()
        self._renamed: dict[str, str] = {}  # a draft that goes on after Pass B decided about its first part has a new id
        self.facts: dict[str, dict[str, Any]] = {}  # the same, for each track
        self.sections: list[Section] = []
        self._lock = threading.RLock()
        self._saved: tuple[int, int, int] | None = None

    # -- the log -------------------------------------------------------------------------------------

    def _publish(self, after: dict[str, Placed], why: Mapping[str, str], by: Mapping[str, list[str]] | None = None, more: Sequence[dict[str, Any]] = ()) -> dict[str, Any] | None:
        """Move to the next revision. Every difference becomes a line in the log, so nothing can go without one."""
        changes, locked = [], []

        def change(op: str, path: str, target: str | None, before: Any, new: Any, reason: str) -> None:
            changes.append({"op": op, "path": path, "target_id": target, "before": before, "after": new, "reason": reason})

        for i, (track, e) in self.events.items():
            if i not in after:
                assert i in why, f"{i} would go without a reason"
                change("supersede", f"/tracks/{track}/events", i, _dump(track, e), {"superseded_by": list((by or {}).get(i, []))}, why[i])
        for i, (track, e) in after.items():
            old = self.events.get(i)
            if old is None:
                change("add", f"/tracks/{track}/events", i, None, _dump(track, e.model_copy(update={"status": "refined"}) if e.status == "locked" else e), why.get(i) or ("heard_live" if e.status == "draft" else "refined"))
                self._used.add(i)
            elif old != (track, e):
                a, b = _dump(*old), _dump(track, e)
                keys = [k for k in b if a.get(k) != b[k] and not (k == "status" and b[k] == "locked")]
                if keys:
                    change("update", f"/tracks/{track}/events", i, {k: a.get(k) for k in keys}, {k: b[k] for k in keys}, why.get(i, "refined"))
            if e.status == "locked" and (old is None or old[1].status != "locked"):
                locked.append(i)
        if locked:
            change("lock", "/", None, None, {"locked_until_sample": self.locked, "events": locked}, "no_later_window_can_change_it")
        changes += more
        if not changes:
            return None
        diff = {"from_revision": self.revision, "to_revision": self.revision + 1, "created_at": now(), "refinement_status": self.status, "changes": changes}
        check_contract("revision", diff)
        with open(self.root / "revisions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(diff, ensure_ascii=False) + "\n")
        self.revision += 1
        self.events = after
        return diff

    def note(self, d: Diagnostic) -> None:
        with self._lock:
            for i, old in enumerate(self.diagnostics):
                if (old.code, old.message) == (d.code, d.message):
                    if old.start_sample is None or d.start_sample is None:
                        return
                    if d.start_sample <= (old.end_sample or 0) and old.start_sample <= (d.end_sample or 0):  # windows overlap, and so do their notes
                        ends = max(old.end_sample or 0, d.end_sample or 0)
                        self.diagnostics[i] = old.model_copy(update={"start_sample": min(old.start_sample, d.start_sample), "end_sample": ends})
                        return
            self.diagnostics.append(d)

    def _new_id(self, *parts: object) -> str:
        i, k = event_id(*parts), 0
        while i in self._used:
            k += 1
            i = event_id(*parts, k)
        self._used.add(i)
        return i

    # -- Pass A --------------------------------------------------------------------------------------

    def draft(self, events: Sequence[Placed], bpm: tuple[float, float] | None = None) -> dict[str, Any] | None:
        """Add quick guesses, or bring them up to date. What Pass B has already decided about stays as it is."""
        with self._lock:
            after = dict(self.events)
            for track, e in events:
                if (e := self._still_open(e)) is not None:
                    after[e.id] = (track, e)
            if bpm:
                self.draft_bpm = bpm
            return self._publish(after, {i: "heard_more" for i in self.events})

    def _still_open(self, e: Event) -> Event | None:
        i = self._renamed.get(e.id, e.id)
        if e.start_sample < self.judged:
            at = self.judged
            if isinstance(e, SpeechEvent):
                words = [w for w in e.words if w.start_sample + w.end_sample >= 2 * at]
                if not words:
                    return None
                e = e.model_copy(update={"start_sample": words[0].start_sample, "start_sec": words[0].start_sec, "words": words, "text": " ".join(w.text for w in words)})
            elif e.end_sample - at >= WORTH_SEC * self.sr and e.type != "drum_hit" and e.type != "note":
                e = e.model_copy(update={"start_sample": at, "start_sec": at / self.sr})
            else:
                return None
        decided = i not in self.events or self.events[i][1].status != "draft"
        if decided and i in self._used:  # Pass B replaced the first part or kept it, so what goes on is an event of its own
            i = self._renamed[e.id] = self._new_id("rest", i)
        return e.model_copy(update={"id": i})

    # -- Pass B --------------------------------------------------------------------------------------

    def refine(self, w: Window) -> dict[str, Any] | None:
        """Take over what a window found: drafts give way, and everything up to the end of `w.settle` is locked."""
        with self._lock:
            sr, end = self.sr, w.start + w.mix.shape[1]
            cut, lock_to = w.settle
            assert cut == self.locked, "windows must come in order"
            assert w.start <= cut, "there is a hole between two windows"
            judged = end if w.last else end - round(EDGE_SEC * sr)
            names: dict[str, str] = {}
            fresh: list[Placed] = []
            for track, events in w.events.items():
                for e in events:
                    moved = _shift(e, w.start, sr)
                    if w.last or moved.start_sample < judged:
                        moved = moved.model_copy(update={"id": self._new_id(moved.type, track, moved.start_sample, e.id), "source_pass": "B", "status": "refined"})
                        names[e.id] = moved.id
                        fresh.append((track, moved))

            def is_draft(e: Event) -> bool:  # a draft that survived the last window but lies after its cut is judged once more
                return e.source_pass == "A" and e.status != "locked" and (e.status == "draft" or e.start_sample >= cut)

            near = cut - LOOK_BACK_SEC * sr
            old = [p for p in self.events.values() if not is_draft(p[1]) and (p[1].status != "locked" or p[1].end_sample >= near)]
            joined = continue_events(old, fresh, cut, sr)
            for i in joined.retold:
                track, e = joined.after[i]
                assert isinstance(e, SpeechEvent)
                joined.after[i] = (track, retell(e, self._voice(e, w), sr))

            after = {i: p for i, p in self.events.items() if i not in {p[1].id for p in old}}
            after.update(joined.after)
            why, by = dict(joined.why), {}
            waiting = {i: p for i, p in after.items() if is_draft(p[1]) and p[1].start_sample < judged}
            for v in self._judge(waiting, [e for _, e in joined.after.values()], w, judged, after, why):
                i = v.event.id
                if v.survives:
                    after[i] = (v.track, v.event)
                    why[i] = v.reason
                    continue
                after.pop(i, None) if i in waiting and after.get(i) == waiting[i] else None
                why.setdefault(i, v.reason)
                by[i] = v.by
                for r in v.by if v.reason == "replaced_by_pass_b" else ():
                    track, e = after[r]
                    if e.status != "locked":
                        after[r] = (track, e.model_copy(update={"supersedes": [*e.supersedes, i]}))

            self._settle_audio(w)
            self._settle_regions(w, names, joined.ids, after)
            changes = self._settle_music(w, end)
            self.locked, self.judged = lock_to, max(self.judged, judged)
            self.status = "refining"
            for i, (track, e) in after.items():
                if e.status == "refined" and e.end_sample <= lock_to:
                    after[i] = (track, e.model_copy(update={"status": "locked"}))
            for d in w.diagnostics:
                self.note(self._placed(d, w.start))
            for c in w.components:
                if c not in self.components:
                    self.components.append(c)
            return self._publish(after, why, by, changes)

    def _placed(self, d: Diagnostic, by: int) -> Diagnostic:
        if d.start_sample is None:
            return d
        return d.model_copy(update={"start_sample": d.start_sample + by, "end_sample": None if d.end_sample is None else d.end_sample + by})

    def _judge(self, waiting: dict[str, Placed], refined: list[Event], w: Window, judged: int, after: dict[str, Placed], why: dict[str, str]) -> list[Verdict]:
        """Drafts against events. Live words that go on beyond the window are split, and their later part stays a draft."""
        drafts = []
        for i, (track, e) in waiting.items():
            if isinstance(e, SpeechEvent) and e.end_sample > judged:
                if not w.transcribed:
                    continue
                later = [x for x in e.words if x.start_sample + x.end_sample >= 2 * judged]
                if later:
                    after[i] = (track, e.model_copy(update={"start_sample": later[0].start_sample, "start_sec": later[0].start_sec, "words": later, "text": " ".join(x.text for x in later)}))
                    why[i] = "first_part_replaced_by_pass_b"
                    continue
            drafts.append((track, e))
        if not drafts:
            return []
        y = resample(w.mix.mean(0), self.sr)
        onsets = w.start / self.sr + pick_peaks(flux(y)) * HOP_SEC
        first = min(e.start_sample for _, e in drafts) - self.sr
        verdicts = judge_drafts(drafts, [r for r in refined if r.end_sample >= first], onsets.tolist(), w.transcribed)
        once = [Verdict(v.track, v.event.model_copy(update={"confidence": waiting[v.event.id][1].confidence}), True, v.reason) if v.survives and waiting[v.event.id][1].status == "refined" else v for v in verdicts]
        return once  # the confidence is halved once, not again by every window

    def _voice(self, e: SpeechEvent, w: Window) -> np.ndarray:
        """Mono audio of a sentence that may have begun in an earlier window."""
        a, b, cut = e.start_sample, e.end_sample, self.locked
        if e.transcribed_from == "mix":
            return self.original.read(a, b).mean(0)
        early = [v.spool.read(a, min(b, cut)) for v in self.lanes.values() if v.role == "vocals"]
        late = [x[:, max(a, cut) - w.start : max(b, cut) - w.start] for role, _, x in w.lanes.values() if role == "vocals"]
        first = np.sum(early, axis=0) if early else np.zeros((self.original.channels, max(0, min(b, cut) - a)), np.float32)
        second = np.sum(late, axis=0) if late else np.zeros((self.original.channels, max(0, b - max(a, cut))), np.float32)
        return np.concatenate([first, second], axis=1).mean(0)

    def _settle_audio(self, w: Window) -> None:
        cut, lock_to = w.settle
        a, b = cut - w.start, lock_to - w.start
        mix, channels = w.mix[:, a:b], self.original.channels
        seam = min(round(SEAM_SEC * self.sr), b - a) if cut else 0
        rise = (np.arange(seam, dtype=np.float32) + 0.5) / max(1, seam)
        parts = {}
        for name in dict.fromkeys([*self.lanes, *w.lanes]):
            here = w.lanes.get(name)
            if name not in self.lanes:
                assert here
                spool = Spool(self.root / "stems" / f"{name}.wav", self.sr, channels)
                for k in range(0, cut, 10 * self.sr):
                    spool.append(np.zeros((channels, min(10 * self.sr, cut - k)), np.float32))
                self.lanes[name] = _Lane(here[0], here[1], spool, np.zeros((channels, 0), np.float32))
            lane = self.lanes[name]
            x = here[2][:, a:b].astype(np.float32) if here else np.zeros_like(mix)
            tail = np.pad(lane.tail, ((0, 0), (0, max(0, seam - lane.tail.shape[1]))))[:, :seam]
            x[:, :seam] = x[:, :seam] * rise + tail * (1 - rise)
            lane.tail = here[2][:, b : b + round(SEAM_SEC * self.sr)].copy() if here else np.zeros((channels, 0), np.float32)
            if here and here[1] != lane.method:
                lane.method = "derived_mask"
            parts[name] = x
        residual = compute_residual(mix, parts)
        test = null_test(mix, parts, residual)
        self._peak_error = max(self._peak_error, test.peak_error)
        self._loudest_residual = max(self._loudest_residual, float(np.max(np.abs(residual), initial=0)))
        if self._residual is None:
            self._residual = Spool(self.root / "stems" / "residual.wav", self.sr, channels)

        m = mix.astype(np.float64).ravel()
        self._mix_energy += float(m @ m)
        audits = {t.track: t for t in w.audit.per_track}
        for name, x in {**parts, "residual": residual}.items():
            v, sums = x.astype(np.float64).ravel(), self._sums.setdefault(name, _Sums())
            energy = float(v @ v)
            sums.energy += energy
            sums.projection += float(v @ m)
            if t := audits.get(name):
                sums.explained += energy * (t.event_coverage_pct or 0) / 100
                sums.leaked += energy * (t.bleed_pct or 0) / 100
            spool = self._residual if name == "residual" else self.lanes[name].spool
            spool.append(x)
            spool.flush()

    def _settle_regions(self, w: Window, names: Mapping[str, str], ids: Mapping[str, str], after: dict[str, Placed]) -> None:
        """Every stretch of leftover sound names the event that reports it. Its event may since have joined an earlier one."""
        cut, lock_to = w.settle
        for r in w.audit.significant_residual_regions:
            a, b = r.start_sample + w.start, r.end_sample + w.start
            if not cut <= a < lock_to:
                continue
            i = names.get(r.event_id, "")
            i = ids.get(i, i)
            if i not in after:
                shared = {k: min(b, e.end_sample) - max(a, e.start_sample) for k, (_, e) in after.items() if e.type != "chord" and e.source_pass == "B"}
                i = max(shared, key=lambda k: shared[k], default="")
                if not i or shared[i] <= 0:
                    i = self._new_id("region", a, b)
                    span = {"start_sample": a, "end_sample": b, "start_sec": a / self.sr, "end_sec": b / self.sr}
                    after[i] = ("residual", UnclassifiedEvent(id=i, **span, confidence=0, source="residual_audit", reason="significant_residual", level_dbfs=r.level_dbfs, spectral_centroid_hz=0))
            self.regions.append(ResidualRegion(start_sample=a, end_sample=b, level_dbfs=r.level_dbfs, event_id=i))

    def _settle_music(self, w: Window, end: int) -> list[dict[str, Any]]:
        """The beat grid and the key over everything heard so far."""
        t0, lock_to = w.start / self.sr, w.settle[1] / self.sr
        cut = w.settle[0] / self.sr
        beats, downs = w.beats + t0, w.downbeats + t0
        if len(beats):
            self._beat_confidence.append((w.beat_confidence, len(beats)))
        settled, down = beats[(beats >= cut) & (beats < lock_to)], downs[(downs >= cut) & (downs < lock_to)]
        marks = np.concatenate([*self._beats, beats[beats >= cut]])
        downbeats = np.concatenate([*self._downbeats, downs[downs >= cut]])
        self._beats.append(settled)
        self._downbeats.append(down)
        before = {"bpm": self.grid.bpm if self.grid else None, "beats": len(self.grid.beats) if self.grid else 0}
        self.grid = None
        if len(marks) >= 4:
            regular, filled = regular_beats(marks)
            if len(regular) >= 4:
                c = np.array(self._beat_confidence)
                track = BeatTrack(regular, downbeats, float(np.average(c[:, 0], weights=c[:, 1])), np.flatnonzero(filled))
                self.grid = build_grid(track, end, self.sr)
        after = {"bpm": self.grid.bpm if self.grid else None, "beats": len(self.grid.beats) if self.grid else 0}
        out = []
        if after != before:
            out.append({"op": "update", "path": "/beat_grid", "target_id": None, "before": before, "after": after, "reason": "more_beats_heard"})
        if len(w.chroma):
            at = w.start + np.arange(len(w.chroma)) / len(w.chroma) * w.mix.shape[1]
            self._chroma = np.concatenate([self._chroma, w.chroma[(at >= w.settle[0]) & (at < w.settle[1])]])
        key = key_of(self._chroma) if w.settle[1] >= self.sr else None
        if key != self.key:
            out.append({"op": "update", "path": "/meta/key", "target_id": None, "before": self.key and self.key.model_dump(), "after": key and key.model_dump(), "reason": "more_music_heard"})
            self.key = key
        return out

    def finish(self, meta: dict[str, Any], facts: dict[str, dict[str, Any]], sections: list[Section]) -> None:
        """Lock the project for good, with what was measured over the whole recording."""
        with self._lock:
            assert self.locked == self.original.frames, "there is sound that no window has settled"
            assert all(e.status == "locked" for _, e in self.events.values()), "an event was left open"
            self.more, self.facts, self.sections, self.status = meta, facts, sections, "locked"
            told = {"measured": sorted(meta), "tracks": sorted(facts), "sections": len(sections)}
            self._publish(self.events, {}, more=[
                {"op": "update", "path": "/meta", "target_id": None, "before": None, "after": told, "reason": "whole_recording_measured"},
                {"op": "lock", "path": "/", "target_id": None, "before": None, "after": {"locked_until_sample": self.locked}, "reason": "recording_finished"},
            ])  # fmt: skip

    def audio(self, name: str) -> np.ndarray:
        """The settled part of a track, from the disk."""
        spool = self._residual if name == "residual" else self.lanes[name].spool
        assert spool
        return spool.read(0, spool.frames)

    # -- the scene as it is now ----------------------------------------------------------------------

    def _audit(self, n: int) -> ResidualAudit:
        while self._measured < n:
            x = self.original.read(self._measured, min(n, self._measured + 10 * self.sr)).astype(np.float64).ravel()
            self._heard_energy += float(x @ x)
            self._loudest = max(self._loudest, float(np.max(np.abs(x), initial=0)))
            self._measured += len(x) // self.original.channels
        open_energy = max(0.0, self._heard_energy - self._mix_energy) if n > self.locked else 0.0  # not separated yet, so residual
        rest = self._sums.get("residual", _Sums())
        total = self._mix_energy + open_energy
        residual_energy = rest.energy + open_energy
        share = 100 * (rest.projection + open_energy) / total if total else None
        per_track = []
        for name, s in self._sums.items():
            if name != "residual":
                per_track.append(TrackAudit(
                    track=name, energy=s.energy, projection_pct=100 * s.projection / total if total else None,
                    event_coverage_pct=min(100.0, 100 * s.explained / s.energy) if s.energy else None,
                    bleed_pct=min(100.0, 100 * s.leaked / s.energy) if s.energy else None,
                ))  # fmt: skip
        stems = sum(t.energy for t in per_track)
        tolerance = TOLERANCE * max(1.0, self._loudest, self._loudest_residual)
        return ResidualAudit(
            mix_energy=total,
            named_tracks_pct=None if share is None else 100 - share,
            residual_pct=share,
            residual_to_mix_db=10 * float(np.log10(residual_energy / total)) if residual_energy and total else None,
            per_track=per_track,
            null_test=NullTestResult(peak_error=self._peak_error, tolerance=tolerance, passed=self._peak_error <= tolerance),
            event_coverage_pct=min(100.0, 100 * sum(s.explained for k, s in self._sums.items() if k != "residual") / stems) if stems else None,
            significant_residual_regions=sorted(self.regions, key=lambda r: r.start_sample),
        )

    def tracks(self) -> list[Track]:
        by: dict[str, list[Event]] = {name: [] for name in (*self.lanes, "residual")}
        for track, e in self.events.values():
            place = self.grid.position(e.start_sample) if self.grid else None
            by.setdefault(track, []).append(e.model_copy(update={"position": place}))
        out = []
        for name, events in by.items():
            lane = self.lanes.get(name)
            events.sort(key=lambda e: (e.start_sample, e.type, getattr(e, "midi_pitch", 0)))
            has_audio = lane is not None or (name == "residual" and self._residual is not None)
            role: Any = lane.role if lane else name
            method: StemMethod = lane.method if lane else "residual" if name == "residual" else "pending"
            out.append(Track(name=name, role=role, stem_audio_path=f"stems/{name}.wav" if has_audio else None, stem_method=method, events=events).model_copy(update=self.facts.get(name, {})))
        return sorted(out, key=lambda t: (ORDER.index(t.role), t.name))

    def scene(self) -> Scene:
        with self._lock:
            n = self.original.frames
            grid, guess = self.grid, self.draft_bpm or (None, 0.0)
            meta = Meta(
                original_audio_path="original.wav", duration_sec=n / self.sr, duration_samples=n, sample_rate=self.sr, channels=self.original.channels,
                bpm=grid.bpm if grid else guess[0], bpm_confidence=grid.bpm_confidence if grid else guess[1],
                time_signature=grid.time_signature if grid else None, key=self.key, capture_source=self.source, created_at=self.created,
                revision_id=self.revision, refinement_status=self.status, locked_until_sample=self.locked,
            )  # fmt: skip
            return Scene(
                project_id=self.project_id, meta=meta.model_copy(update=self.more), beat_grid=grid.to_schema() if grid else [], timeline_sections=self.sections, tracks=self.tracks(),
                residual_audit=self._audit(n),
                provenance=Provenance(app_version=eardaw.__version__, device=self.device, quality=self.quality, components=self.components),
                diagnostics=self.diagnostics,
            )  # fmt: skip

    def save(self) -> None:
        """Let everybody else see the current revision."""
        with self._lock:
            if self._saved == (self.revision, self.original.frames, len(self.diagnostics)):
                return
            self.original.flush()
            write_scene(self.root, self.scene())
            self._saved = (self.revision, self.original.frames, len(self.diagnostics))

    def close(self) -> None:
        with self._lock:
            for spool in (self.original, self._residual, *(v.spool for v in self.lanes.values())):
                if spool:
                    spool.close()


def _events_json(events: Sequence[Event]) -> str:
    return ",\n".join(e.model_dump_json() for e in events)


def write_scene(root: Path, scene: Scene) -> None:
    """One event per line, and a few at a time. Turning a long scene into text at once stops every other thread, and the
    sound device waits for one of them: measured, 88 ms with 15,000 events."""
    part, empty = root / "scene.json.part", '"events": []'
    frame = scene.model_copy(update={"tracks": [t.model_copy(update={"events": []}) for t in scene.tracks]}).model_dump_json(indent=1)
    head, *rest = frame.split(empty)  # inside a text, the quotes would be escaped
    assert len(rest) == len(scene.tracks)
    with open(part, "w", encoding="utf-8") as f:
        f.write(head)
        for t, after in zip(scene.tracks, rest, strict=True):
            f.write('"events": [')
            for k in range(0, len(t.events), 100):
                f.write((",\n" if k else "\n") + _events_json(t.events[k : k + 100]))
            f.write("]" + after)
        f.write("\n")
    os.replace(part, root / "scene.json")
