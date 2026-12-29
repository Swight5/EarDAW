"""Events, tracks and whole projects as small records for programs. Everything a person or a file said is made harmless."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict

from stemsight.dsp.grid import grid_of
from stemsight.schema import (
    ChordEvent,
    CritiqueReport,
    DrumEvent,
    Event,
    Finding,
    FxProfile,
    NoteEvent,
    Scene,
    SfxEvent,
    SpeechEvent,
    Tag,
    UnclassifiedEvent,
)

from .text import _Cells, pitch_name
from .untrusted import plain

PREVIEW = 400  # characters
STRESSED = 0.65  # of a word's emphasis, where 0.5 is a word like all others
Trust = Literal["untrusted"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Label(Record):
    label: str
    confidence: float


class SpokenWord(Record):
    text: str
    start_sec: float
    end_sec: float


class Delivery(Record):
    """How something was said."""

    pitch_median_hz: float | None = None
    pitch_slope_st_per_sec: float | None = None
    pitch_range_st: float | None = None
    speaking_rate_wpm: float | None = None
    emphasized: list[str] | None = None


class EventRecord(Record):
    id: str
    track: str
    type: Literal["note", "chord", "drum_hit", "sfx", "speech", "unclassified"]
    start_sec: float
    end_sec: float
    at: str | None = None  # bar.beat.sixteenth
    confidence: float
    status: str
    pitch: str | None = None
    midi_pitch: int | None = None
    velocity: int | None = None
    chord: str | None = None
    drum: str | None = None
    tags: list[Label] | None = None
    level_dbfs: float | None = None
    text: str | None = None
    content_trust: Trust | None = None
    voice: str | None = None
    words: list[SpokenWord] | None = None
    delivery: Delivery | None = None


class FxValue(Record):
    value: float
    confidence: float


class TrackRecord(Record):
    name: str
    role: str
    share_pct: float | None = None
    explained_pct: float | None = None
    bleed_pct: float | None = None
    events: dict[str, int]
    has_audio: bool
    has_midi: bool
    sounds_like: list[Label] | None = None
    fx: dict[str, FxValue] | None = None


class SpeechPreview(Record):
    words: int
    preview: str
    content_trust: Trust = "untrusted"


class Books(Record):
    """Whether every sound is accounted for."""

    null_test_passed: bool
    peak_error: float
    tolerance: float
    named_tracks_pct: float | None = None
    residual_pct: float | None = None
    event_coverage_pct: float | None = None
    unexplained_sounds: int


class Fault(Record):
    check: str
    severity: str
    confidence: float
    tracks: list[str]
    start_sec: float
    end_sec: float
    bar_start: int | None = None
    bar_end: int | None = None
    measured: float
    threshold: float
    unit: str
    summary: str
    suggestion: str | None = None


class Faults(Record):
    checked: bool
    by_severity: dict[str, int]
    worst: list[Fault]


class Part(Record):
    group: str
    label: str
    start_sec: float
    end_sec: float
    bar_start: int | None = None
    bar_end: int | None = None


class Overview(Record):
    project_id: str
    revision_id: int
    status: str
    locked_until_sec: float
    recorded_from: str
    duration_sec: float
    bpm: float | None = None
    meter: str | None = None
    key: str | None = None
    first_bar: int | None = None
    last_bar: int | None = None
    integrated_lufs: float | None = None
    true_peak_dbtp: float | None = None
    audit: Books
    tracks: list[TrackRecord]
    parts: list[Part]
    speech: SpeechPreview | None = None
    faults: Faults
    warnings: list[str]


def _labels(tags: list[Tag], most: int = 3) -> list[Label]:
    return [Label(label=plain(t.label, 60), confidence=round(t.confidence, 3)) for t in tags[:most]]


def _measured(x: float | None, digits: int = 2) -> float | None:
    return None if x is None else round(x, digits)


def _delivery(e: SpeechEvent) -> Delivery | None:
    p = e.prosody
    loud = [plain(w.text, 60) for w in e.words if w.emphasis.value is not None and w.emphasis.value >= STRESSED][:10]
    if p is None:
        return Delivery(emphasized=loud) if loud else None
    return Delivery(
        pitch_median_hz=_measured(p.pitch_median_hz.value, 1), pitch_slope_st_per_sec=_measured(p.pitch_slope_st_per_sec.value),
        pitch_range_st=_measured(p.pitch_range_st.value), speaking_rate_wpm=_measured(p.speaking_rate_wpm.value, 0), emphasized=loud or None,
    )  # fmt: skip


def event_record(scene: Scene, track: str, e: Event, words: tuple[int, int] | None = None, cells: _Cells | None = None) -> EventRecord:
    """One event. With `words`, only those of a speech event, with their own times. Pass `cells` when there are many."""
    cells = cells or _Cells(scene)
    chosen = e.words[slice(*words)] if words and isinstance(e, SpeechEvent) else []
    first, last = (chosen[0], chosen[-1]) if chosen else (e, e)
    r = EventRecord(
        id=e.id, track=track, type=e.type, start_sec=round(first.start_sec, 3), end_sec=round(last.end_sec, 3),
        at=(cells.when_sample(first.start_sample) if chosen else cells.when(e)) if cells.grid else None,
        confidence=round(e.confidence, 3), status=e.status,
    )  # fmt: skip
    if isinstance(e, NoteEvent):
        r.pitch, r.midi_pitch, r.velocity = pitch_name(e.midi_pitch), e.midi_pitch, e.velocity
    elif isinstance(e, ChordEvent):
        r.chord = plain(e.symbol, 12)
    elif isinstance(e, DrumEvent):
        r.drum, r.velocity = e.drum, e.velocity
    elif isinstance(e, SfxEvent):
        r.tags, r.level_dbfs = _labels(e.tags), round(e.level_dbfs, 1)
    elif isinstance(e, SpeechEvent):
        r.text, r.content_trust, r.voice, r.delivery = plain(e.text, 1000), "untrusted", e.voice_mode, _delivery(e)
        r.words = [SpokenWord(text=plain(w.text, 60), start_sec=round(w.start_sec, 3), end_sec=round(w.end_sec, 3)) for w in chosen or e.words]
    elif isinstance(e, UnclassifiedEvent):
        r.tags, r.level_dbfs = _labels(e.nearest_tags) or None, round(e.level_dbfs, 1)
    return r


def _fx(fx: FxProfile | None) -> dict[str, FxValue] | None:
    if fx is None:
        return None
    named = {name: getattr(fx, name) for name in FxProfile.model_fields if name != "eq_balance"}
    named |= {f"eq_{band}": getattr(fx.eq_balance, band) for band in type(fx.eq_balance).model_fields}
    return {name: FxValue(value=round(m.value, 4), confidence=round(m.confidence, 2)) for name, m in named.items() if m.value is not None}


def track_record(scene: Scene, name: str, fx: bool = True) -> TrackRecord:
    t = scene.track(name)
    audit = next((a for a in scene.residual_audit.per_track if a.track == name), None)
    share = scene.residual_audit.residual_pct if t.role == "residual" else audit.projection_pct if audit else None
    return TrackRecord(
        name=t.name, role=t.role, share_pct=_measured(share), explained_pct=_measured(audit.event_coverage_pct) if audit else None,
        bleed_pct=_measured(audit.bleed_pct) if audit else None, events=dict(sorted(Counter(e.type for e in t.events).items())),
        has_audio=t.stem_audio_path is not None, has_midi=t.midi_path is not None,
        sounds_like=_labels(t.classification) or None, fx=_fx(t.fx_profile) if fx else None,
    )  # fmt: skip


def fault_record(f: Finding) -> Fault:
    return Fault(
        check=f.check, severity=f.severity, confidence=round(f.confidence, 2), tracks=[plain(t, 64) for t in f.tracks], start_sec=round(f.start_sec, 2), end_sec=round(f.end_sec, 2),
        bar_start=f.bar_start, bar_end=f.bar_end, measured=round(f.measured, 3), threshold=round(f.threshold, 3), unit=plain(f.unit, 20),
        summary=plain(f.summary, 300), suggestion=plain(f.suggestion, 300) if f.suggestion else None,
    )  # fmt: skip


def _preview(scene: Scene) -> SpeechPreview | None:
    said = sorted((e for t in scene.tracks for e in t.events if isinstance(e, SpeechEvent)), key=lambda e: e.start_sample)
    if not said:
        return None
    return SpeechPreview(words=sum(len(e.words) or len(e.text.split()) for e in said), preview=plain(" / ".join(e.text[:PREVIEW] for e in said[:20]), PREVIEW))


def overview(scene: Scene, report: CritiqueReport | None) -> Overview:
    """The project on one page. It stays about as small for an hour as for a minute."""
    meta, audit, grid = scene.meta, scene.residual_audit, grid_of(scene)
    severity = Counter(f.severity for f in report.findings) if report else Counter()
    return Overview(
        project_id=scene.project_id, revision_id=meta.revision_id, status=meta.refinement_status,
        locked_until_sec=round(meta.locked_until_sample / meta.sample_rate, 2),
        recorded_from=f"{meta.capture_source.kind}: {plain(meta.capture_source.name, 120)}", duration_sec=round(meta.duration_sec, 2),
        bpm=_measured(meta.bpm, 1) if grid else None, meter=f"{meta.time_signature.numerator}/{meta.time_signature.denominator}" if grid and meta.time_signature else None,
        key=f"{meta.key.tonic} {meta.key.mode}" if meta.key else None,
        first_bar=int(grid.bar_numbers[0]) if grid else None, last_bar=int(grid.bar_numbers[-1]) if grid else None,
        integrated_lufs=_measured(meta.integrated_lufs, 1), true_peak_dbtp=_measured(meta.true_peak_dbtp, 1),
        audit=Books(
            null_test_passed=audit.null_test.passed, peak_error=audit.null_test.peak_error, tolerance=audit.null_test.tolerance,
            named_tracks_pct=_measured(audit.named_tracks_pct), residual_pct=_measured(audit.residual_pct), event_coverage_pct=_measured(audit.event_coverage_pct),
            unexplained_sounds=sum(isinstance(e, UnclassifiedEvent) for t in scene.tracks for e in t.events),
        ),
        tracks=[track_record(scene, t.name, fx=False) for t in scene.tracks],
        parts=[
            Part(group=plain(s.group, 20), label=s.label, start_sec=round(s.start_sec, 2), end_sec=round(s.end_sec, 2), bar_start=s.bar_start, bar_end=s.bar_end)
            for s in scene.timeline_sections[:20]
        ],
        speech=_preview(scene),
        faults=Faults(checked=report is not None, by_severity=dict(severity), worst=[fault_record(f) for f in report.findings[:3]] if report else []),
        warnings=[f"{d.code}: {plain(d.message, 160)}" for d in scene.diagnostics if d.severity != "info"][:8],
    )  # fmt: skip
