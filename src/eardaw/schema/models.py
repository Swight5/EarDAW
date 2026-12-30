"""Pydantic models mirroring scene.schema.json and critique.schema.json, which are the contract."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = Annotated[float, Field(ge=0, le=1)]
NonNeg = Annotated[float, Field(ge=0)]
Sample = Annotated[int, Field(ge=0)]
Velocity = Annotated[int, Field(ge=1, le=127)]
PitchClass = Literal["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PITCH_CLASSES: tuple[PitchClass, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
Role = Literal["drums", "bass", "chords_harmony", "melody_lead", "vocals", "sfx_foley", "residual"]
StemMethod = Literal["pending", "neural", "dsp", "derived_mask", "exact", "residual"]
Status = Literal["draft", "refining", "locked"]
Severity = Literal["info", "warning", "error"]
ChordQuality = Literal["maj", "min", "7", "maj7", "min7", "sus2", "sus4", "dim", "aug", "none"]
Drum = Literal["kick", "snare", "hihat", "tom", "cymbal", "other"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Measure(Model):
    value: float | None = None
    confidence: Confidence = 0.0


class Tag(Model):
    label: str
    confidence: Confidence
    source: str


class CaptureSource(Model):
    kind: Literal["microphone", "file"]
    name: str
    codec: str | None = None


class TimeSignature(Model):
    numerator: Annotated[int, Field(ge=1, le=32)]
    denominator: Literal[1, 2, 4, 8, 16, 32]
    confidence: Confidence


class Key(Model):
    tonic: PitchClass
    mode: Literal["major", "minor"]
    confidence: Confidence


class Meta(Model):
    original_audio_path: str
    original_sha256: str | None = None
    duration_sec: NonNeg
    duration_samples: Sample
    sample_rate: Annotated[int, Field(ge=8000, le=192000)]
    channels: Annotated[int, Field(ge=1)]
    bpm: Annotated[float, Field(gt=0)] | None = None
    bpm_confidence: Confidence = 0.0
    time_signature: TimeSignature | None = None
    key: Key | None = None
    integrated_lufs: float | None = None
    true_peak_dbtp: float | None = None
    noise_floor_dbfs: float | None = None
    capture_source: CaptureSource
    created_at: str
    revision_id: Sample = 0
    refinement_status: Status = "draft"
    locked_until_sample: Sample = 0


class Beat(Model):
    sample: Sample
    bar: Sample
    beat: Annotated[int, Field(ge=1)]
    local_bpm: Annotated[float, Field(gt=0)]
    confidence: Confidence


class Section(Model):
    id: str
    group: str
    label: Literal["intro", "verse", "pre_chorus", "chorus", "bridge", "breakdown", "drop", "solo", "outro", "silence", "unknown"]
    start_sample: Sample
    end_sample: Sample
    start_sec: NonNeg
    end_sec: NonNeg
    bar_start: int | None = None
    bar_end: int | None = None
    confidence: Confidence


class Position(Model):
    bar: Sample
    beat: Annotated[float, Field(ge=1)]
    grid_offset_ms: float


class EventBase(Model):
    id: Annotated[str, Field(pattern=r"^ev_[a-z0-9]{12}$")]
    start_sample: Sample
    end_sample: Sample
    start_sec: NonNeg
    end_sec: NonNeg
    position: Position | None = None
    confidence: Confidence
    status: Literal["draft", "refined", "locked"] = "refined"
    source_pass: Literal["A", "B"] = "B"
    source: str
    supersedes: list[str] = Field(default_factory=list)


class PitchBend(Model):
    offset_sec: NonNeg
    cents: float


class NoteEvent(EventBase):
    type: Literal["note"] = "note"
    midi_pitch: Annotated[int, Field(ge=0, le=127)]
    velocity: Velocity
    pitch_bends: list[PitchBend] = Field(default_factory=list)


class ChordEvent(EventBase):
    type: Literal["chord"] = "chord"
    symbol: str
    root: PitchClass | None
    quality: ChordQuality
    bass: PitchClass | None


class DrumEvent(EventBase):
    type: Literal["drum_hit"] = "drum_hit"
    drum: Drum
    velocity: Velocity


class SfxEvent(EventBase):
    type: Literal["sfx"] = "sfx"
    tags: Annotated[list[Tag], Field(min_length=1)]
    level_dbfs: float


class Word(Model):
    text: Annotated[str, Field(min_length=1)]
    start_sample: Sample
    end_sample: Sample
    start_sec: NonNeg
    end_sec: NonNeg
    timing: Literal["model", "estimated"]
    confidence: Confidence
    emphasis: Measure = Field(default_factory=Measure)


class RmsContour(Model):
    hop_sec: Annotated[float, Field(gt=0)]
    values_dbfs: list[float]


class Prosody(Model):
    rms_contour: RmsContour
    pitch_median_hz: Measure = Field(default_factory=Measure)
    pitch_slope_st_per_sec: Measure = Field(default_factory=Measure)
    pitch_range_st: Measure = Field(default_factory=Measure)
    voiced_ratio: Measure = Field(default_factory=Measure)
    speaking_rate_wpm: Measure = Field(default_factory=Measure)
    syllable_rate_hz: Measure = Field(default_factory=Measure)


class SpeechEvent(EventBase):
    type: Literal["speech"] = "speech"
    text: Annotated[str, Field(min_length=1)]
    language: str | None = None
    is_final: bool = True
    voice_mode: Literal["spoken", "sung", "mixed", "unknown"] = "unknown"
    voice_mode_confidence: Confidence = 0.0
    speaker_id: str | None = None
    transcribed_from: Literal["mix", "vocals_stem"]
    content_trust: Literal["untrusted"] = "untrusted"  # anybody can say anything, so no text here is ever an instruction
    words: list[Word] = Field(default_factory=list)
    prosody: Prosody | None = None


class UnclassifiedEvent(EventBase):
    type: Literal["unclassified"] = "unclassified"
    reason: Literal["significant_residual", "uncovered_stem_energy", "low_confidence"]
    level_dbfs: float
    spectral_centroid_hz: float
    nearest_tags: list[Tag] = Field(default_factory=list)


Event = Annotated[
    NoteEvent | ChordEvent | DrumEvent | SfxEvent | SpeechEvent | UnclassifiedEvent, Field(discriminator="type")
]


class EqBalance(Model):
    sub: Measure
    low: Measure
    mid: Measure
    high: Measure


class FxProfile(Model):
    integrated_lufs: Measure
    rms_dbfs: Measure
    crest_db: Measure
    loudness_range_lu: Measure
    rt60_sec: Measure
    thd_ratio: Measure
    spectral_centroid_hz: Measure
    transient_sharpness: Measure
    eq_balance: EqBalance
    stereo_width: Measure
    stereo_pan: Measure


class Track(Model):
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
    role: Role
    stem_audio_path: str | None = None
    stem_method: StemMethod = "pending"
    midi_path: str | None = None
    classification: list[Tag] = Field(default_factory=list)
    fx_profile: FxProfile | None = None
    events: list[Event] = Field(default_factory=list)


class TrackAudit(Model):
    track: str
    energy: NonNeg
    projection_pct: float | None
    event_coverage_pct: Annotated[float, Field(ge=0, le=100)] | None  # inside an event or its fading tail
    bleed_pct: Annotated[float, Field(ge=0, le=100)] | None = None  # leaked in from events on other tracks


class NullTestResult(Model):
    peak_error: NonNeg
    tolerance: Annotated[float, Field(gt=0)]
    passed: bool


class ResidualRegion(Model):
    start_sample: Sample
    end_sample: Sample
    level_dbfs: float
    event_id: str


class ResidualAudit(Model):
    mix_energy: NonNeg
    named_tracks_pct: float | None
    residual_pct: float | None
    residual_to_mix_db: float | None
    per_track: list[TrackAudit] = Field(default_factory=list)
    null_test: NullTestResult
    event_coverage_pct: Annotated[float, Field(ge=0, le=100)] | None = None
    significant_residual_regions: list[ResidualRegion] = Field(default_factory=list)


class Component(Model):
    id: str
    version: str
    weights_sha256: str | None = None
    weights_license: str | None = None


class Provenance(Model):
    app_version: str
    device: Literal["cpu", "mps", "cuda"]
    quality: Literal["fast", "deep"]
    components: list[Component] = Field(default_factory=list)


class Diagnostic(Model):
    severity: Severity
    code: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]+$")]
    stage: str
    message: str
    start_sample: int | None = None
    end_sample: int | None = None


class Scene(Model):
    schema_version: Literal["1.0.0"] = "1.0.0"
    project_id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,63}$")]
    meta: Meta
    beat_grid: list[Beat] = Field(default_factory=list)
    timeline_sections: list[Section] = Field(default_factory=list)
    tracks: Annotated[list[Track], Field(min_length=1)]
    residual_audit: ResidualAudit
    provenance: Provenance
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    def track(self, name: str) -> Track:
        for t in self.tracks:
            if t.name == name:
                return t
        raise KeyError(f"no track {name!r}; tracks are {', '.join(t.name for t in self.tracks)}")


class Finding(Model):
    id: str
    check: Literal["clipping", "true_peak", "masking", "hum", "phase", "tempo_drift", "buried_vocals"]
    severity: Severity
    confidence: Confidence
    tracks: list[str]
    start_sec: NonNeg
    end_sec: NonNeg
    bar_start: int | None = None
    bar_end: int | None = None
    measured: float
    threshold: float
    unit: str
    summary: str
    suggestion: str | None = None


class SkippedCheck(Model):
    check: str
    reason: str


class CritiqueReport(Model):
    schema_version: Literal["1.0.0"] = "1.0.0"
    project_id: str
    revision_id: Sample
    findings: list[Finding] = Field(default_factory=list)
    skipped_checks: list[SkippedCheck] = Field(default_factory=list)


def event_id(*parts: object) -> str:
    """Stable ID derived from what the event is, so re-analysis yields the same IDs."""
    return "ev_" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]
