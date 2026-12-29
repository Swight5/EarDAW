"""A song that this program plays itself, so that everything in it is known: `stemsight demo`.

The notes, words and hits in the project are the ones that were played, not ones that were found by listening. What can be
measured is measured as always: loudness, effects, the residual, and the faults of the mix. One fault is planted: in the
chorus, the bass moves down to where the kick is.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from stemsight.engine.offline import Analysis

SR, BPM = 44100, 104
BEAT = 60 / BPM
BAR = 4 * BEAT
FORM = (("intro", 4), ("verse", 8), ("chorus", 8), ("outro", 4))
SONG = (("Em", 4, "min"), ("C", 0, "maj"), ("G", 7, "maj"), ("D", 2, "maj"))  # one bar each, over and over
VOICINGS = {"Em": (52, 59, 64, 67), "C": (52, 55, 60, 64), "G": (50, 55, 59, 67), "D": (50, 57, 62, 66)}
LOW = {"Em": 28, "C": 24, "G": 31, "D": 26}  # the chorus' bass, in the octave of the kick
MELODY = ((0, 76, 1.5), (1.5, 79, 0.5), (2, 78, 1), (3, 76, 1), (4, 76, 1), (5, 74, 1), (6, 72, 2), (8, 71, 1.5), (9.5, 74, 0.5), (10, 79, 1), (11, 78, 1), (12, 74, 2), (14, 69, 1), (15, 74, 1))
WORDS = ("hello agent can you hear me", "now you know every sound")
LINES = ((5.0, WORDS[0]), (85.0, WORDS[1]))  # beats from the start
CREATED = "2026-01-01T00:00:00Z"  # not the real time, so that every run makes the same project
PEAK = 0.8


def _tone(pitch: float, harmonics: tuple[float, ...], seconds: float, vibrato: float = 0.0, detune: float = 0.0) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    hz = 440 * 2 ** ((pitch + detune / 100 - 69) / 12)
    phase = 2 * np.pi * hz * (t - vibrato * np.cos(2 * np.pi * 5.5 * t) / 100)
    return sum((a * np.sin(k * phase) for k, a in enumerate(harmonics, 1) if k * hz < 16000), np.zeros(len(t)))


def _shaped(x: np.ndarray, attack: float, release: float, decay: float = 0.0) -> np.ndarray:
    t = np.arange(len(x)) / SR
    return x * np.clip(t / attack, 0, 1) * np.clip((t[-1] - t) / release, 0, 1) * np.exp(-decay * t)


def _noise(rng: np.random.Generator, seconds: float, low: float, high: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    x = sosfilt(butter(2, (low, high), "band", fs=SR, output="sos"), rng.standard_normal(round(seconds * SR)))
    return x / np.max(np.abs(x))


def _drums(rng: np.random.Generator) -> dict[str, tuple[np.ndarray, float]]:
    """The sound of each drum, and where it stands between left (-1) and right (1)."""

    def sweep(high: float, low: float, seconds: float, fall: float, decay: float) -> np.ndarray:
        t = np.arange(round(seconds * SR)) / SR
        return _shaped(np.sin(2 * np.pi * (low * t + (high - low) * (1 - np.exp(-fall * t)) / fall)), 0.001, 0.02, decay)

    snare = 0.75 * _shaped(_noise(rng, 0.2, 900, 9000), 0.001, 0.02, 20) + 0.45 * sweep(240, 185, 0.2, 40, 24)
    return {
        "kick": (sweep(190, 47, 0.3, 45, 9), 0.0), "snare": (snare, 0.0), "hihat": (_shaped(_noise(rng, 0.08, 7000, 15000), 0.001, 0.01, 55), 0.3),
        "tom": (sweep(170, 105, 0.3, 18, 10), -0.35), "cymbal": (_shaped(_noise(rng, 1.6, 4000, 15000), 0.002, 0.2, 2.6), -0.3),
    }  # fmt: skip


def _pattern(bar: int) -> list[tuple[float, str, float]]:
    """(beat, drum, loudness) in a bar, counted from 0."""
    if bar < 2 or bar >= 22:
        return []
    out = [(k / 2, "hihat", 0.5 if k % 2 else 0.75) for k in range(8)]
    if bar < 4 or bar >= 20:
        return out
    if bar < 12:
        out += [(0, "kick", 1.0), (2.5, "kick", 0.85), (1, "snare", 0.9), (3, "snare", 0.9)]
        if bar == 11:
            out = [h for h in out if h[0] < 2] + [(2, "tom", 0.7), (2.5, "tom", 0.8), (3, "tom", 0.9), (3.5, "snare", 0.9)]
        return out
    return out + [(b, "kick", 1.0) for b in range(4)] + [(1, "snare", 1.0), (3, "snare", 1.0)] + ([(0, "cymbal", 0.8)] if bar in (12, 16) else [])


def build(progress: Callable[[str, float], None] = lambda stage, fraction: None) -> Analysis:
    """Play the song and write down what was played. Every call gives the same result."""
    import stemsight
    from stemsight.dsp.drums import DrumHit
    from stemsight.dsp.fx import fx_profile
    from stemsight.dsp.harmony import Chord
    from stemsight.dsp.loudness import integrated_lufs, noise_floor_dbfs, rms_dbfs, true_peak_dbtp
    from stemsight.dsp.notes import Note
    from stemsight.dsp.rhythm import BeatTrack, build_grid
    from stemsight.engine.accounting import balance
    from stemsight.engine.events import Clock, chord_event, drum_event, finish, note_event, sfx_event
    from stemsight.engine.naming import Namer
    from stemsight.engine.offline import ORDER, Analysis, _project_id
    from stemsight.engine.speech import retell
    from stemsight.plugins import PluginContext
    from stemsight.plugins.registry import Registry
    from stemsight.schema import (
        CaptureSource,
        Diagnostic,
        Key,
        Meta,
        Provenance,
        Scene,
        Section,
        SpeechEvent,
        Tag,
        Track,
        Word,
        event_id,
    )

    from .voice import word

    rng = np.random.default_rng(104)
    bars = sum(n for _, n in FORM)
    n = round(bars * BAR * SR)
    grid = build_grid(BeatTrack(np.arange(bars * 4) * BEAT, np.arange(bars) * BAR, 1.0), n, SR)
    clock = Clock(SR, n, grid)
    sound = {k: np.zeros((2, n)) for k in ORDER if k != "residual"}
    strange = np.zeros((2, n))
    events: defaultdict[str, list[Any]] = defaultdict(list)
    levels: list[tuple[Any, ...]] = []

    def put(out: np.ndarray, sec: float, x: np.ndarray, gain: float, pan: float = 0.0) -> float:
        """Mix `x` in at `sec` and return where it ends."""
        a = round(sec * SR)
        b = min(n, a + x.shape[-1])
        out[:, a:b] += gain * np.array([[min(1, 1 - pan)], [min(1, 1 + pan)]]) * x[..., : b - a]
        return b / SR

    progress("playing the drums", 0)
    kit = _drums(rng)
    gains = {"kick": 0.5, "snare": 0.34, "hihat": 0.12, "tom": 0.4, "cymbal": 0.16}
    for bar in range(bars):
        for beat, drum, loud in _pattern(bar):
            at = bar * BAR + beat * BEAT
            x, pan = kit[drum]
            end = put(sound["drums"], at, x, gains[drum] * loud, pan)
            events["drums"].append(drum_event(clock, "drums", DrumHit(at, end, drum, round(110 * loud), 1.0)))  # type: ignore[arg-type]

    progress("playing the instruments", 0)

    def play(track: str, at: float, pitch: int, x: np.ndarray, gain: float, velocity: int, pan: float = 0.0) -> None:
        events[track].append(note_event(clock, track, Note(at, put(sound[track], at, x, gain, pan), pitch, velocity, 1.0)))

    for bar in range(bars):
        name, root, quality = SONG[bar % 4]
        at = bar * BAR
        events["chords_harmony"].append(chord_event(clock, "chords_harmony", Chord(at, at + BAR, root, quality, None, 1.0)))  # type: ignore[arg-type]
        soft = 0.75 if 12 <= bar < 20 else 1.0
        for i, p in enumerate(VOICINGS[name]):
            keys = np.stack([_tone(p, (1, 0.45, 0.2, 0.12, 0.06), BAR - 0.05, detune=d) for d in (-3, 3)])
            play("chords_harmony", at, p, np.stack([_shaped(x, 0.02, 0.25, 0.5) for x in keys]), 0.05 * soft, 70, (i - 1.5) * 0.12)
        if 4 <= bar < 12:  # two octaves above the kick, and silent while it sounds
            for beat in (1, 1.5, 2, 3.5):
                play("bass", at + beat * BEAT, LOW[name] + 24, _shaped(_tone(LOW[name] + 24, (1, 0.5, 0.3, 0.15), 0.46 * BEAT), 0.006, 0.05), 0.11, 90)
        elif 12 <= bar < 20:
            for beat in range(4):
                play("bass", at + beat * BEAT, LOW[name], _shaped(_tone(LOW[name], (1, 0.35, 0.22, 0.12, 0.06), 0.94 * BEAT), 0.006, 0.05), 0.3, 110)
    for part in range(2):
        for beat, pitch, beats in MELODY:
            lead = _tone(pitch, (1, 0.05, 0.33, 0.04, 0.18, 0.03, 0.1), beats * BEAT * 0.94, vibrato=0.012)
            play("melody_lead", (12 + 4 * part) * BAR + beat * BEAT, pitch, _shaped(lead, 0.015, 0.06), 0.07, 95, 0.15)

    progress("saying the words", 0)
    spoken: list[tuple[float, float, list[tuple[str, float, float]]]] = []
    for beat, line in LINES:
        at, said = beat * BEAT, []
        words = line.split()
        for i, w in enumerate(words):
            high = 150 - 40 * i / len(words)
            end = put(sound["vocals"], at, word(w, (high, high - 12), SR, rng), 0.3)
            said.append((w, at, end))
            at = end + 0.07
        spoken.append((said[0][1], said[-1][2], said))

    progress("making noises", 0)
    rise = _noise(rng, 2 * BEAT, 400, 9000) * np.linspace(0, 1, round(2 * BEAT * SR)) ** 2
    boom = _shaped(0.8 * _noise(rng, 1.8, 40, 400), 0.002, 0.3, 2.5)
    t = np.arange(round(1.6 * SR)) / SR
    bell = _shaped(sum((a * np.sin(2 * np.pi * f * t) for f, a in ((1568, 1.0), (3136 * 1.01, 0.5), (4704 * 1.03, 0.3))), np.zeros(len(t))), 0.002, 0.2, 3)
    for sec, x, gain, pan, label in ((11 * BAR + 2 * BEAT, rise, 0.16, -0.4, "Whoosh, swoosh, swish"), (12 * BAR, boom, 0.3, 0.0, "Boom"), (23 * BAR, bell, 0.08, 0.4, "Bell")):
        levels.append((sec, put(sound["sfx_foley"], sec, x, gain, pan), label))
    t = np.arange(round(0.7 * SR)) / SR  # belongs to no track, so only the residual has it
    put(strange, 21.25 * BAR, _shaped(np.sin(2 * np.pi * 900 * t + 6 * np.sin(2 * np.pi * 31 * t)), 0.02, 0.1), 0.11, -0.5)

    scale = PEAK / float(np.max(np.abs(sum(sound.values(), strange))))
    stems = {k: np.ascontiguousarray(x * scale, np.float32) for k, x in sound.items()}
    mix = np.ascontiguousarray(sum((x.astype(np.float64) for x in stems.values()), strange * scale), np.float32)
    for start, end, label in levels:
        level = rms_dbfs(stems["sfx_foley"][:, round(start * SR) : round(end * SR)])
        events["sfx_foley"].append(sfx_event(clock, "sfx_foley", start, end, [Tag(label=label, confidence=1.0, source="demo")], -120.0 if level is None else level, "demo"))

    def span(a: float, b: float) -> dict[str, Any]:
        return {k: v for k, v in clock.span(a, b).items() if k != "position"}

    for start, end, said in spoken:
        e = SpeechEvent(
            id=event_id("speech", "vocals", round(start * SR)), **clock.span(start, end), confidence=1.0, source="demo", text=" ".join(w for w, *_ in said), language="en",
            transcribed_from="vocals_stem", words=[Word(text=w, **span(a, b), timing="model", confidence=1.0) for w, a, b in said],
        )  # fmt: skip
        told = retell(e, stems["vocals"].mean(0)[e.start_sample : e.end_sample], SR)
        events["vocals"].append(told.model_copy(update={"voice_mode": "spoken", "voice_mode_confidence": 1.0}))
    for found in events.values():
        found[:] = [e.model_copy(update={"source": "demo"}) for e in found]

    progress("looking for what is left over", 0)
    residual, audit = balance(mix, stems, events, clock, Namer(Registry(), PluginContext("cpu", Path())))
    audio = {**stems, "residual": residual}
    progress("measuring the tracks", 0)
    with ThreadPoolExecutor(4) as pool:
        effects = list(pool.map(lambda k: fx_profile(audio[k], SR), ORDER))
    sections, bar = [], 0
    for i, (label, length) in enumerate(FORM, 1):
        sections.append(Section(id=f"section_{i}", group="ABCD"[i - 1], label=label, **span(bar * BAR, (bar + length) * BAR), bar_start=bar + 1, bar_end=bar + length, confidence=1.0))  # type: ignore[arg-type]
        bar += length
    scene = Scene(
        project_id=_project_id("demo", mix),
        meta=Meta(
            original_audio_path="original.wav", duration_sec=n / SR, duration_samples=n, sample_rate=SR, channels=2,
            bpm=grid.bpm, bpm_confidence=1.0, time_signature=grid.time_signature, key=Key(tonic="E", mode="minor", confidence=1.0),
            integrated_lufs=integrated_lufs(mix, SR), true_peak_dbtp=true_peak_dbtp(mix, SR), noise_floor_dbfs=noise_floor_dbfs(mix, SR),
            capture_source=CaptureSource(kind="file", name="demo.wav", codec="made by stemsight demo"),
            created_at=CREATED, revision_id=1, refinement_status="locked", locked_until_sample=n,
        ),
        beat_grid=grid.to_schema(), timeline_sections=sections,
        tracks=[
            Track(
                name=k, role=k, stem_audio_path=f"stems/{k}.wav", stem_method="residual" if k == "residual" else "exact",  # type: ignore[arg-type]
                fx_profile=fx, events=finish(events[k]),
            )
            for k, fx in zip(ORDER, effects, strict=True)
        ],
        residual_audit=audit, provenance=Provenance(app_version=stemsight.__version__, device="cpu", quality="fast"),
        diagnostics=[Diagnostic(severity="info", code="DEMO", stage="demo", message="this is the built-in demo: its notes, words and hits are the ones that were played, not ones that were found by listening")],
    )  # fmt: skip
    return Analysis(scene, audio, mix, SR, grid)
