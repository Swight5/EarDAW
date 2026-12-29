"""Analyses a whole recording: separates it, transcribes every part, and accounts for all of it."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

import numpy as np

import stemsight
from stemsight.audit.residual import compute_residual
from stemsight.dsp.drums import DrumHit, classify_drums
from stemsight.dsp.effects import Effect, find_effects, take_out
from stemsight.dsp.fx import fx_profile
from stemsight.dsp.grid import BeatGrid
from stemsight.dsp.harmony import Chord, find_chords, key_of, pitch_classes
from stemsight.dsp.kit import find_foreign
from stemsight.dsp.loudness import integrated_lufs, noise_floor_dbfs, rms_dbfs, true_peak_dbtp
from stemsight.dsp.notes import Note, transcribe
from stemsight.dsp.onsets import resample
from stemsight.dsp.rhythm import BeatTrack, beat_network, build_grid, track_beats_dsp, track_beats_neural
from stemsight.dsp.structure import find_sections
from stemsight.models import tagger
from stemsight.models.basic_pitch import NoteActivity, note_activity
from stemsight.models.labels import WHO
from stemsight.models.runtime import BUNDLED
from stemsight.models.weights import (
    MANIFEST,
    Weight,
    WeightError,
    default_cache,
    fetch,
    is_cached,
    is_offline,
)
from stemsight.plugins import AudioBuffer, PluginContext, PluginError, can_run
from stemsight.plugins.base import Device
from stemsight.plugins.pool import Pool
from stemsight.plugins.registry import Registry, discover
from stemsight.schema import (
    CaptureSource,
    Component,
    Diagnostic,
    Event,
    Key,
    Meta,
    Provenance,
    ResidualAudit,
    Scene,
    Section,
    Severity,
    StemMethod,
    Tag,
    Track,
)
from stemsight.separation import run_separation
from stemsight.separation.lanes import find_melody, split_melody

from .accounting import balance
from .content import Content, listen
from .events import Clock, chord_event, drum_event, finish, note_event, sfx_event, unclassified_event
from .naming import Namer
from .speech import Heard, hear_speech

SILENT_DB = -60.0
EDGE_SEC = 0.03  # crossfade where a stretch of sound moves from one lane to another
STEADY, STEADY_ALONE = 0.25, 0.5  # pulse strength needed with and without other signs of music; speech reaches 0.12
BASS_TOP = 67  # MIDI
BEATS = "beat_this-final0.ckpt"
ORDER = ("drums", "bass", "chords_harmony", "melody_lead", "vocals", "sfx_foley", "residual")
Progress = Callable[[str, float], None]


@dataclass(frozen=True)
class Options:
    quality: Literal["fast", "deep"] = "fast"
    speech: bool = True
    language: str | None = None
    separator: str | None = None
    transcriber: str | None = None
    device: Device | None = None
    cache_dir: Path | None = None
    config: Mapping[str, object] = field(default_factory=dict)


@dataclass
class Analysis:
    scene: Scene
    audio: dict[str, np.ndarray]  # track name to (channels, frames), residual included
    mix: np.ndarray
    sample_rate: int
    grid: BeatGrid | None


@dataclass
class _Lane:
    role: Any
    audio: np.ndarray
    method: StemMethod


def devices(preferred: Device | None = None) -> list[Device]:
    """Devices to try, best first. The CPU is always the last resort."""
    found: list[Device] = []
    try:
        import torch
    except ImportError:
        return ["cpu"]
    if torch.cuda.is_available():
        found.append("cuda")
    if torch.backends.mps.is_available():
        found.append("mps")
    found.append("cpu")
    return [preferred, *(["cpu"] if preferred != "cpu" else [])] if preferred else found


def _level(x: np.ndarray) -> float:
    """Level in dBFS, with digital silence far below anything audible."""
    level = rms_dbfs(x)
    return -120.0 if level is None else level


def choose(registry: Registry, kind: str, wanted: str | None, usual: Sequence[str]) -> list[Any]:
    """The requested plugin first, then the usual ones that are installed."""
    chosen = [registry.get(kind, wanted)] if wanted else []
    known = {e.id for e in registry.list(kind)}
    return chosen + [registry.get(kind, name) for name in usual if name in known and name != wanted]


def usual_plugins(kind: str, options: Options) -> list[str]:
    """The plugins tried for this quality, best first."""
    deep = options.quality == "deep"
    if kind == "separators":
        return ["htdemucs", "dsp_hpss"] if deep else ["dsp_hpss"]
    return ["mlx_whisper", "faster_whisper"] if deep else ["faster_whisper", "mlx_whisper"]


def missing_weights(options: Options, registry: Registry) -> list[Weight]:
    """Model files this analysis would have to download."""
    cache = options.cache_dir or default_cache()
    ctx = PluginContext("cpu", cache, {"quality": options.quality, **options.config})
    needed: list[Weight] = []
    for kind, wanted, on in (("separators", options.separator, True), ("asr_dictation", options.transcriber, options.speech)):
        ready = (p for p in choose(registry, kind, wanted, usual_plugins(kind, options)) if can_run(p, ctx).ok) if on else iter(())
        if first := next(ready, None):
            try:
                needed += first.downloads(ctx)
            except PluginError:
                raise
            except Exception as e:  # going on would let it fetch files that nobody was asked about
                raise PluginError(f"{first.id} crashed when asked what it needs to download ({type(e).__name__}: {e})") from e
    if options.quality == "deep" and find_spec("beat_this") and not is_offline():
        needed.append(MANIFEST[BEATS])
    return [w for w in needed if not is_cached(w, cache)]


def _window(spans: Sequence[tuple[float, float]], n: int, sr: int) -> np.ndarray:
    """1 inside the spans and 0 outside, with short ramps between."""
    w = np.zeros(n, np.float32)
    ramp = max(1, int(EDGE_SEC * sr))
    for start, end in spans:
        a, b = max(0, int(start * sr)), min(n, int(end * sr))
        if b <= a:
            continue
        piece = np.ones(b - a, np.float32)
        r = min(ramp, (b - a) // 2)
        if r and a > 0:
            piece[:r] = np.linspace(0, 1, r, dtype=np.float32)
        if r and b < n:
            piece[-r:] = np.linspace(1, 0, r, dtype=np.float32)
        w[a:b] = np.maximum(w[a:b], piece)
    return w


class Analyzer:
    """Works in three steps: `explore` hears what is there, `settle` puts it into lanes, and `account` balances the books.

    A file is analysed in one piece by `run`. A live session does the steps itself for one window after the other.
    """

    def __init__(self, mix: np.ndarray, sr: int, options: Options, registry: Registry, progress: Progress = lambda stage, fraction: None, pool: Pool | None = None):
        self.pool = pool or Pool()
        self.mix, self.sr, self.options, self.registry, self.progress = mix, sr, options, registry, progress
        self.mono, self.n = mix.mean(0), mix.shape[1]
        self.cache = options.cache_dir or default_cache()
        self.devices: list[Device] = devices(options.device) if options.quality == "deep" or options.device else ["cpu"]
        self.ctx = PluginContext(self.devices[0], self.cache, {"quality": options.quality, **options.config})
        self.diagnostics: list[Diagnostic] = []
        self.components: list[Component] = []
        self.lanes: dict[str, _Lane] = {}
        self.events: defaultdict[str, list[Event]]
        self.grid: BeatGrid | None = None
        self.beats: BeatTrack | None = None
        self.chroma = np.zeros((0, 12))  # pitch classes of the instruments, from which the key is read
        self.notes: dict[str, list[Note]] = {}
        self.hits: dict[str, list[DrumHit]] = {}
        self.chords: list[Chord] = []
        self.foreign: list[float] = []  # when a sound strikes that a separator took for a drum
        self.events = defaultdict(list)

    def note(self, severity: Severity, code: str, stage: str, message: str, span: tuple[float, float] | None = None) -> None:
        a, b = (int(span[0] * self.sr), int(span[1] * self.sr)) if span else (None, None)
        self.diagnostics.append(Diagnostic(severity=severity, code=code, stage=stage, message=message, start_sample=a, end_sample=b))

    def used(self, model: str) -> None:
        """Record a model that ships with StemSight."""
        m = BUNDLED[model]
        self.components.append(Component(id=m.id, version=m.version, weights_sha256=m.sha256, weights_license=m.license))

    # -- what is in the recording ------------------------------------------------------------------

    def find_beats(self, content: Content) -> BeatGrid | None:
        track: BeatTrack | None = None
        if self.options.quality == "deep":
            track = self._neural_beats()
        if track is None:
            track = track_beats_dsp(self.mono, self.sr)
        if track is None or track.confidence < (STEADY if content.has_music else STEADY_ALONE):
            return None
        inside = np.flatnonzero([content.is_musical(t) for t in track.beats])
        if len(inside) < 4:
            return None
        track.beats = track.beats[inside[0] : inside[-1] + 1]  # drop beats laid over talking before or after a song
        self.beats = track
        return build_grid(track, self.n, self.sr)

    def _neural_beats(self) -> BeatTrack | None:
        if find_spec("beat_this") is None:
            self.note("info", "BEATS_DSP", "beats", "beat_this is not installed, so the simpler beat tracker was used")
            return None
        weight = MANIFEST[BEATS]
        try:
            if is_offline() and not is_cached(weight, self.cache):
                raise WeightError(f"{BEATS} is not downloaded and offline mode is on")
            path = self.pool.value(BEATS, lambda: fetch(weight, self.cache, progress=lambda f: self.progress("downloading the beat tracker", f)))
            network = self.pool.value("beat_this", lambda: beat_network(str(path)))
            track = track_beats_neural(self.mono, self.sr, network)
        except Exception as e:  # a failed model must not cost the user the analysis
            self.note("warning", "BEATS_DSP", "beats", f"beat_this could not run ({type(e).__name__}: {e}); the simpler tracker was used")
            return None
        self.components.append(Component(id="beat_this", version="1.1", weights_sha256=weight.sha256, weights_license=weight.license))
        return track

    def separate(self) -> None:
        plugins = choose(self.registry, "separators", self.options.separator, usual_plugins("separators", self.options))
        out = run_separation(
            AudioBuffer(self.mix, self.sr), plugins, self.devices, self.cache, dict(self.ctx.config), lambda f: self.progress("separating", f), self.pool
        )
        self.diagnostics += out.diagnostics
        self.ctx = PluginContext(out.device, self.cache, self.ctx.config)
        if out.plugin is None:
            return
        weights = [MANIFEST[w] for w in out.plugin.weights if w in MANIFEST] or [None]
        for w in weights:
            self.components.append(Component(id=out.plugin.id, version=out.plugin.version, weights_sha256=w.sha256 if w else None, weights_license=w.license if w else None))
        for stem, x in out.stems.items():
            role = out.roles[stem]
            alone = sum(r == role for r in out.roles.values()) == 1
            name = role if alone else re.sub(r"[^a-z0-9_]", "_", stem.lower())
            if _level(x) < SILENT_DB:
                self.note("info", "SILENT_STEM", "separation", f"the {name} stem was close to silent, so it stays in the residual")
            else:
                self.lanes[name] = _Lane(role, x, out.plugin.method)

    def by_role(self, role: str) -> dict[str, _Lane]:
        return {k: v for k, v in self.lanes.items() if v.role == role}

    def lane(self, role: str) -> _Lane:
        """The lane with this role, created empty when it does not exist."""
        if role not in self.lanes:
            self.lanes[role] = _Lane(role, np.zeros_like(self.mix), "derived_mask")
        return self.lanes[role]

    # -- speech ------------------------------------------------------------------------------------

    def hear(self) -> tuple[Heard, bool]:
        """(what was said, whether it came from a vocal stem)."""
        plugins = choose(self.registry, "asr_dictation", self.options.transcriber, usual_plugins("asr_dictation", self.options)) if self.options.speech else []
        vocals = [v.audio for v in self.by_role("vocals").values()]
        source = np.sum(vocals, axis=0) if vocals else self.mix
        self.used("silero_vad.onnx")
        heard = hear_speech(AudioBuffer(source, self.sr), plugins, self.ctx, "vocals_stem" if vocals else "mix", self.options.language, self.pool)
        if not self.options.speech:
            heard.diagnostics = [d for d in heard.diagnostics if d.code != "SPEECH_NOT_TRANSCRIBED"]
        self.diagnostics += heard.diagnostics
        if heard.plugin and heard.events:
            w = next((w for name, w in MANIFEST.items() if heard.model_name and name.startswith(heard.model_name)), None)
            self.components.append(Component(id=heard.plugin.id, version=heard.plugin.version, weights_sha256=w.sha256 if w else None, weights_license=heard.plugin.weights_license))
        return heard, bool(vocals)

    # -- lanes for sounds that are not music ---------------------------------------------------------

    def move_plain_sound(self, content: Content, heard: Heard, has_stem: bool) -> None:
        """Outside music, instrument stems are meaningless: voice goes to vocals, everything else to sfx_foley."""
        spans = content.plain_spans()
        if not spans:
            return
        w = _window(spans, self.n, self.sr)
        voice = _window([(a / self.sr, b / self.sr) for a, b in heard.voice_spans], self.n, self.sr)
        rest = compute_residual(self.mix, {k: v.audio for k, v in self.lanes.items()})
        sfx = self.lane("sfx_foley")
        if has_stem:
            for lane in self.by_role("vocals").values():
                moved = lane.audio * (w * (1 - voice))
                lane.audio = lane.audio - moved
                sfx.audio += moved
            for lane in self.lanes.values():
                if lane.role not in ("vocals", "sfx_foley"):
                    moved = lane.audio * w
                    lane.audio = lane.audio - moved
                    sfx.audio += moved
            sfx.audio += rest * w
            return
        everything = rest * w
        for lane in self.lanes.values():
            if lane.role != "sfx_foley":
                moved = lane.audio * w
                lane.audio = lane.audio - moved
                everything += moved
        if np.any(w * voice):
            self.lane("vocals").audio += everything * voice
        sfx.audio += everything * (1 - voice)

    def drop_empty_lanes(self) -> None:
        for name in [k for k, v in self.lanes.items() if _level(v.audio) < SILENT_DB]:
            del self.lanes[name]

    # -- music -------------------------------------------------------------------------------------

    def transcribe_notes(self, content: Content, heard: Heard) -> dict[str, NoteActivity]:
        spoken = [(e.start_sec, e.end_sec) for e in heard.events if e.voice_mode == "spoken"]
        activity = {}
        for name, lane in self.lanes.items():
            if lane.role not in ("bass", "chords_harmony", "melody_lead", "vocals"):
                continue
            self.progress(f"transcribing {name}", 0)
            y = lane.audio.mean(0)
            activity[name] = note_activity(resample(y, self.sr))
            notes = transcribe(y, self.sr, high=BASS_TOP if lane.role == "bass" else 108, activity=activity[name])
            notes = [n for n in notes if content.is_musical(n.start)]
            if lane.role == "vocals":
                notes = [n for n in notes if not any(a <= n.start < b for a, b in spoken)]
            self.notes[name] = notes
        if activity:
            self.used("nmp.onnx")
        return activity

    def find_harmony(self, content: Content, activity: Mapping[str, NoteActivity]) -> None:
        harmony, bass = self.by_role("chords_harmony"), self.by_role("bass")
        acts = [activity[k] for k in (*harmony, *bass)]
        if not acts:
            return
        low = np.sum([v.audio.mean(0) for v in bass.values()], axis=0) if bass else None
        if harmony:
            x = np.sum([v.audio.mean(0) for v in harmony.values()], axis=0)
            act = activity[next(iter(harmony))] if len(harmony) == 1 else None
            chords = find_chords(x, self.sr, self.grid, bass=low, activity=act)
            self.chords = [c for c in chords if c.root is not None and content.is_musical((c.start + c.end) / 2)]
        self.chroma = pitch_classes(NoteActivity(acts[0].onset, np.max([a.note for a in acts], axis=0), acts[0].contour))

    def find_drums(self, content: Content) -> None:
        steady = self.grid is not None and self.grid.bpm_confidence >= STEADY_ALONE
        for name, lane in self.by_role("drums").items():
            self.progress("sorting drum hits", 0)
            y = lane.audio.mean(0)
            hits = [h for h in classify_drums(y, self.sr, self.mono) if steady or content.music_near(h.time)]
            foreign = find_foreign(y, self.sr, hits, self.grid.off_grid if self.grid else None, self.mono)
            self.hits[name] = [h for i, h in enumerate(hits) if i not in foreign.hits]
            self.foreign += foreign.times

    def split_melody(self) -> None:
        """Give an independent top line its own lane, unless the separator already did."""
        harmony = self.by_role("chords_harmony")
        if len(harmony) != 1 or self.by_role("melody_lead"):
            return
        ((name, lane),) = harmony.items()
        notes = self.notes[name]
        top = set(find_melody(notes))
        if not top:
            return
        tune, under = [n for i, n in enumerate(notes) if i in top], [n for i, n in enumerate(notes) if i not in top]
        if not under and not self.chords:  # one instrument playing alone
            self.lanes["melody_lead"] = _Lane("melody_lead", lane.audio, lane.method)
            del self.lanes[name]
        else:
            lead, rest = split_melody(lane.audio, tune, under, self.sr)
            self.lanes["melody_lead"] = _Lane("melody_lead", lead, "derived_mask")
            lane.audio, lane.method = rest, "derived_mask"
        self.notes["melody_lead"], self.notes[name] = tune, under

    # -- everything else ----------------------------------------------------------------------------

    def lift_effects(self, content: Content, heard: Heard, has_stem: bool, namer: Namer, clock: Clock) -> None:
        """Move sounds that nothing explains out of the stems, the residual included, into sfx_foley."""
        self.progress("looking for other sounds", 0)
        parts = {k: v.audio for k, v in self.lanes.items()}
        parts["residual"] = compute_residual(self.mix, parts)
        notes = [n.start for lane in self.notes.values() for n in lane] + [c.start for c in self.chords]
        known = [h.time for hits in self.hits.values() for h in hits if h.drum != "other"]
        known += [w.start_sec for e in heard.events for w in e.words]
        voice = [(a / self.sr, b / self.sr) for a, b in heard.voice_spans]
        busy = {k: voice for k in parts if not has_stem or k in self.by_role("vocals")}
        if self.lanes.get("sfx_foley"):
            busy.pop("sfx_foley", None)
        found = find_effects(parts, self.mix, self.sr, known, busy, self.foreign, notes)
        if not found:
            return

        own = parts.pop("sfx_foley", np.zeros_like(self.mix))
        inside = [Effect(e.start, e.end, e.level_dbfs, e.centroid_hz, e.tonal, [s for s in e.stems if s != "sfx_foley"]) for e in found]
        lifted, rest = take_out(parts, inside, self.sr, [*known, *notes])
        kept = []
        for e, i in zip(found, inside, strict=True):
            a, b = max(0, int((e.start - 0.02) * self.sr)), min(self.n, int((e.end + 0.03) * self.sr))
            tags = namer.tags((own + lifted)[:, a:b], self.sr)[:5]
            in_music = content.is_musical((e.start + e.end) / 2)
            names = namer.names(tags, in_music)
            if not names and e.tonal and i.stems:
                continue  # possibly a note the transcriber missed, so it stays where it is
            kept.append(i)
            self.events["sfx_foley"].append(
                sfx_event(clock, "sfx_foley", e.start, e.end, names, e.level_dbfs, "effect_finder")
                if names
                else unclassified_event(clock, "sfx_foley", e.start, e.end, "low_confidence", e.level_dbfs, e.centroid_hz, namer.hints(tags, in_music))
            )
        if len(kept) < len(inside):
            lifted, rest = take_out(parts, kept, self.sr, [*known, *notes])
        if kept:
            self.lane("sfx_foley").audio = own + lifted
            for name, lane in self.lanes.items():
                if name in rest:
                    lane.audio = rest[name]

    def name_beds(self, content: Content, clock: Clock) -> None:
        """Sounds that carry on for a while, such as rain."""
        for bed in content.beds():
            tags = [Tag(label=label, confidence=min(1.0, p), source="panns") for label, p in bed.tags]
            a, b = int(bed.start * self.sr), int(bed.end * self.sr)
            level = _level(self.mix[:, a:b])
            self.events["sfx_foley"].append(sfx_event(clock, "sfx_foley", bed.start, bed.end, tags, level, "sound_bed"))
            if content.is_musical((bed.start + bed.end) / 2):
                self.note("info", "SOUND_NOT_SEPARATED", "classification", f"{tags[0].label} carries on under the music here; its sound is still spread over the other tracks", (bed.start, bed.end))

    def place_voices(self, content: Content, heard: Heard, has_stem: bool, clock: Clock) -> list[Event]:
        """Speech events, plus a "Speech" or "Singing" tag wherever a voice has no transcript."""
        name = next(iter(self.by_role("vocals")), "vocals")
        placed: list[Event] = []
        for e in heard.events:
            e.position = clock.position(e.start_sample)
            placed.append(e)
        for a, b in heard.voice_spans:
            said = sum(max(0, min(b, e.end_sample) - max(a, e.start_sample)) for e in heard.events)
            if said >= 0.5 * (b - a):
                continue
            start, end = a / self.sr, b / self.sr
            near = np.abs(content.starts + 1.0 - (start + end) / 2) <= 1.0 + (end - start) / 2
            scores = (content.scores[near] if near.any() else content.scores).max(0)
            best = max(tagger.GROUPS["voice"], key=lambda i: scores[i])
            label = WHO.get(tagger.LABELS[best], tagger.LABELS[best])
            tag = Tag(label=label, confidence=round(float(scores[best]), 3), source="panns")
            placed.append(sfx_event(clock, name, start, end, [tag], _level(self.mix[:, a:b]), "voice_detector"))
        self.events[name] += placed
        over_music = [e for e in placed if content.is_musical((e.start_sec + e.end_sec) / 2)]
        if over_music and not has_stem:
            first, last = over_music[0].start_sec, over_music[-1].end_sec
            self.note("info", "VOICE_NOT_SEPARATED", "separation", "a voice sounds over music here, and fast mode cannot isolate it; use deep quality for a vocal stem", (first, last))
        return [] if has_stem else over_music

    # -- the finished scene -------------------------------------------------------------------------

    def explore(self) -> None:
        """What is in the recording, and which parts it separates into."""
        self.progress("listening", 0)
        self.content = content = listen(self.mono, self.sr)
        self.used("panns_mobilenetv2.onnx")
        self.grid = self.find_beats(content)
        self.clock = Clock(self.sr, self.n, self.grid)
        self.separate()
        self.progress("transcribing speech" if self.options.speech else "looking for voices", 0)
        self.heard, self.has_stem = self.hear()
        self.move_plain_sound(content, self.heard, self.has_stem)
        self.drop_empty_lanes()
        self.find_harmony(content, self.transcribe_notes(content, self.heard))
        self.find_drums(content)

    def settle(self, namer: Namer) -> None:
        """Every sound into its lane, and every finding into an event."""
        self.lift_effects(self.content, self.heard, self.has_stem, namer, self.clock)
        self.name_beds(self.content, self.clock)
        self.spread = self.place_voices(self.content, self.heard, self.has_stem, self.clock)
        self.split_melody()
        self.drop_empty_lanes()
        self.write_events(self.clock)

    def account(self, namer: Namer, within: tuple[int, int] | None = None) -> tuple[np.ndarray, ResidualAudit]:
        stems = {k: v.audio for k, v in self.lanes.items()}
        return balance(self.mix, stems, self.events, self.clock, namer, self.spread, self.content.is_musical, within)

    def run(self, source: CaptureSource) -> Analysis:
        self.explore()
        with Namer(self.registry, self.ctx) as namer:
            self.settle(namer)
            residual, audit = self.account(namer)
            stems = {k: v.audio for k, v in self.lanes.items()}
            tracks = self.build_tracks({**stems, "residual": residual}, namer)
        self.diagnostics += namer.diagnostics
        scene = Scene(
            project_id=_project_id(source.name, self.mix),
            meta=self.meta(source, key_of(self.chroma) if self.n >= self.sr else None),
            beat_grid=self.grid.to_schema() if self.grid else [],
            timeline_sections=self.sections(self.content, self.clock),
            tracks=tracks,
            residual_audit=audit,
            provenance=Provenance(app_version=stemsight.__version__, device=self.ctx.device, quality=self.options.quality, components=self.components),
            diagnostics=self.diagnostics,
        )
        return Analysis(scene, {**stems, "residual": residual}, self.mix, self.sr, self.grid)

    def write_events(self, clock: Clock) -> None:
        for name, notes in self.notes.items():
            self.events[name] += [note_event(clock, name, n) for n in notes]
        for name, hits in self.hits.items():
            self.events[name] += [drum_event(clock, name, h) for h in hits]
        if self.chords:
            home = next(iter(self.by_role("chords_harmony")), "chords_harmony")
            self.events[home] += [chord_event(clock, home, c) for c in self.chords]

    def build_tracks(self, audio: Mapping[str, np.ndarray], namer: Namer) -> list[Track]:
        names = {*audio, *(k for k, v in self.events.items() if v)}
        roles = {**{k: v.role for k, v in self.lanes.items()}, "residual": "residual"}
        out = []
        for name in sorted(names, key=lambda k: (ORDER.index(roles.get(k, k)), k)):
            x = audio.get(name)
            self.progress(f"measuring {name}", 0)
            out.append(
                Track(
                    name=name,
                    role=roles.get(name, name),
                    stem_audio_path=None if x is None else f"stems/{name}.wav",
                    stem_method="pending" if x is None else "residual" if name == "residual" else self.lanes[name].method,
                    classification=[] if x is None else namer.instruments(namer.tags(x, self.sr)),
                    fx_profile=None if x is None else fx_profile(x, self.sr),
                    events=finish(self.events[name]),
                )
            )
        return out

    def sections(self, content: Content, clock: Clock) -> list[Section]:
        if not content.has_music:
            return []
        out = []
        for i, s in enumerate(find_sections(self.mono, self.sr, self.grid), 1):
            t = clock.span(s.start, s.end)
            t.pop("position")
            out.append(Section(id=f"section_{i}", group=s.group, label=s.label, **t, bar_start=s.bar_start, bar_end=s.bar_end, confidence=s.confidence))  # type: ignore[arg-type]
        return out

    def meta(self, source: CaptureSource, key: Key | None) -> Meta:
        return Meta(
            original_audio_path="original.wav",
            duration_sec=self.n / self.sr,
            duration_samples=self.n,
            sample_rate=self.sr,
            channels=self.mix.shape[0],
            bpm=self.grid.bpm if self.grid else None,
            bpm_confidence=self.grid.bpm_confidence if self.grid else 0.0,
            time_signature=self.grid.time_signature if self.grid else None,
            key=key,
            integrated_lufs=integrated_lufs(self.mix, self.sr),
            true_peak_dbtp=true_peak_dbtp(self.mix, self.sr),
            noise_floor_dbfs=noise_floor_dbfs(self.mix, self.sr),
            capture_source=source,
            created_at=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            revision_id=1,
            refinement_status="locked",
            locked_until_sample=self.n,
        )


def _project_id(name: str, mix: np.ndarray) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:40] or "audio"
    return f"{slug}-{hashlib.sha256(np.ascontiguousarray(mix)).hexdigest()[:8]}"


def analyze_audio(
    mix: np.ndarray,
    sample_rate: int,
    options: Options | None = None,
    registry: Registry | None = None,
    source: CaptureSource | None = None,
    progress: Progress | None = None,
) -> Analysis:
    """Analyse (channels, frames) float32 audio."""
    mix = np.ascontiguousarray(mix, np.float32)
    analyzer = Analyzer(mix, sample_rate, options or Options(), registry or discover(), progress or (lambda stage, fraction: None))
    return analyzer.run(source or CaptureSource(kind="file", name="audio.wav"))
