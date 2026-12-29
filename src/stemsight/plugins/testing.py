"""Contract tests for plugin authors.

    from stemsight.plugins.testing import SeparatorContract, load_plugin

    class TestMyPlugin(SeparatorContract):
        plugin_cls = load_plugin(__file__)

`sample_analysis` is a small finished analysis whose content is known exactly, for testing anything that reads projects.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest

from stemsight.audit.residual import compute_residual, null_test
from stemsight.models.weights import default_cache
from stemsight.schema import (
    CaptureSource,
    Key,
    Meta,
    Provenance,
    Scene,
    SpeechEvent,
    Tag,
    Track,
    Word,
    event_id,
)
from stemsight.separation import check_stems

from .base import AudioBuffer, PluginContext
from .registry import Registry, load_folder

if TYPE_CHECKING:
    from stemsight.engine.offline import Analysis
    from stemsight.project import ProjectReader

ASR_LICENSES = {"MIT", "Apache-2.0"}


def load_plugin(test_file: str) -> Any:
    return load_folder(Path(test_file).parent)[0]


def test_audio(seconds: float = 3.0, sample_rate: int = 44100, channels: int = 2) -> AudioBuffer:
    """A chord, a pulse and some noise: enough to exercise any plugin."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    x = sum(0.08 * np.sin(2 * np.pi * f * t) for f in (82.4, 329.6, 392.0, 493.9))
    x = x + 0.4 * np.sin(2 * np.pi * 60 * t) * np.exp(-(t % 0.5) * 25)
    x = x + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    y = np.stack([x * (1 - 0.2 * c) for c in range(channels)]).astype(np.float32)
    y.flags.writeable = False
    return AudioBuffer(y, sample_rate)


test_audio.__test__ = False  # type: ignore[attr-defined]


def sample_analysis() -> Analysis:
    """Four bars at 120 BPM, made by hand: drums, bass, chords Em-G-D-A, a sung line, a door and a leftover hiss."""
    from stemsight.dsp.drums import DrumHit
    from stemsight.dsp.harmony import Chord
    from stemsight.dsp.notes import Note
    from stemsight.dsp.rhythm import BeatTrack, build_grid
    from stemsight.engine.accounting import balance
    from stemsight.engine.events import Clock, chord_event, drum_event, finish, note_event, sfx_event
    from stemsight.engine.naming import Namer
    from stemsight.engine.offline import Analysis

    sr, seconds = 22050, 8.0
    n = int(sr * seconds)
    rng = np.random.default_rng(0)
    grid = build_grid(BeatTrack(np.arange(0, seconds, 0.5), np.arange(0, seconds, 2.0), 0.95), n, sr)
    clock = Clock(sr, n, grid)
    sound = {k: np.zeros(n) for k in ("drums", "bass", "chords_harmony", "vocals", "sfx_foley")}
    hiss = np.zeros(n)

    def add(out: np.ndarray, start: float, end: float, wave: Any) -> None:
        a, b = int(start * sr), int(end * sr)
        t = np.arange(b - a) / sr
        edge = np.clip(np.minimum(t, t[::-1]) / 0.005, 0, 1)
        out[a:b] += wave(t) * edge

    def tone(pitch: float, level: float) -> Any:
        hz = 440 * 2 ** ((pitch - 69) / 12)
        return lambda t: level * (np.sin(2 * np.pi * hz * t) + 0.4 * np.sin(4 * np.pi * hz * t))

    events: defaultdict[str, list[Any]] = defaultdict(list)
    for i in range(32):
        at = i * 0.25
        hits = ["hihat", *(["kick"] if i % 8 in (0, 4) else ["snare"] if i % 8 in (2, 6) else [])]
        for drum in hits:
            events["drums"].append(drum_event(clock, "drums", DrumHit(at, at + 0.12, drum, 100 if drum != "hihat" else 60, 0.95)))  # type: ignore[arg-type]
        if "kick" in hits:
            add(sound["drums"], at, at + 0.12, lambda t: 0.4 * np.sin(2 * np.pi * 60 * t) * np.exp(-t * 25))
        if "snare" in hits:
            add(sound["drums"], at, at + 0.12, lambda t: 0.2 * rng.standard_normal(len(t)) * np.exp(-t * 30))
        add(sound["drums"], at, at + 0.12, lambda t: 0.04 * rng.standard_normal(len(t)) * np.exp(-t * 60))
    song = [("Em", 4, "min", (52, 55, 59), 40), ("G", 7, "maj", (55, 59, 62), 43), ("D", 2, "maj", (50, 54, 57), 38), ("A", 9, "maj", (57, 61, 64), 45)]
    for bar, (_, root, quality, pitches, low) in enumerate(song):
        start = bar * 2.0
        events["chords_harmony"].append(chord_event(clock, "chords_harmony", Chord(start, start + 2, root, quality, None, 0.9)))  # type: ignore[arg-type]
        for p in pitches:
            events["chords_harmony"].append(note_event(clock, "chords_harmony", Note(start, start + 1.95, p, 80, 0.9)))
            add(sound["chords_harmony"], start, start + 1.95, tone(p, 0.05))
        for beat in range(4):
            a = start + beat * 0.5
            events["bass"].append(note_event(clock, "bass", Note(a, a + 0.45, low, 95, 0.9)))
            add(sound["bass"], a, a + 0.45, tone(low, 0.12))
    words = [("hey", 0.5, 0.9), ("now", 1.0, 1.4), ("we", 2.0, 2.3), ("are", 2.5, 2.8), ("home", 3.0, 3.8)]
    line = [Word(text=w, **{k: v for k, v in clock.span(a, b).items() if k != "position"}, timing="model", confidence=0.9) for w, a, b in words]
    events["vocals"].append(
        SpeechEvent(
            id=event_id("speech", "vocals"), **clock.span(0.5, 3.8), confidence=0.9, source="sample", text="hey now we are home", language="en",
            voice_mode="sung", voice_mode_confidence=0.9, transcribed_from="vocals_stem", words=line,
        )
    )  # fmt: skip
    for (_, a, b), pitch in zip(words, (64, 67, 67, 66, 64), strict=True):
        events["vocals"].append(note_event(clock, "vocals", Note(a, b, pitch, 100, 0.9)))
        add(sound["vocals"], a, b, tone(pitch, 0.15))
    door = Tag(label="Door", confidence=0.81, source="sample")
    events["sfx_foley"].append(sfx_event(clock, "sfx_foley", 6.25, 6.65, [door], -20.0, "sample"))
    add(sound["sfx_foley"], 6.25, 6.65, lambda t: 0.3 * rng.standard_normal(len(t)) * np.exp(-t * 12))
    add(hiss, 7.2, 7.6, lambda t: 0.05 * rng.standard_normal(len(t)))

    stems = {k: np.stack([x, x]).astype(np.float32) for k, x in sound.items()}
    mix = (np.sum(list(stems.values()), axis=0, dtype=np.float64) + hiss).astype(np.float32)
    residual, audit = balance(mix, stems, events, clock, Namer(Registry(), PluginContext("cpu", Path())))
    audio = {**stems, "residual": residual}
    scene = Scene(
        project_id="sample-song-00000000",
        meta=Meta(
            original_audio_path="original.wav", duration_sec=seconds, duration_samples=n, sample_rate=sr, channels=2,
            bpm=grid.bpm, bpm_confidence=grid.bpm_confidence, time_signature=grid.time_signature, key=Key(tonic="E", mode="minor", confidence=0.8),
            integrated_lufs=-16.5, true_peak_dbtp=-3.2, noise_floor_dbfs=-60.0, capture_source=CaptureSource(kind="file", name="sample song.wav", codec="wav/float"),
            created_at="2026-12-24T12:00:00Z", revision_id=1, refinement_status="locked", locked_until_sample=n,
        ),
        beat_grid=grid.to_schema(),
        timeline_sections=[],
        tracks=[
            Track(
                name=k, role=k, stem_audio_path=f"stems/{k}.wav", stem_method="residual" if k == "residual" else "neural",  # type: ignore[arg-type]
                events=finish(events[k]),
            )
            for k in audio
        ],
        residual_audit=audit,
        provenance=Provenance(app_version="0", device="cpu", quality="fast"),
    )  # fmt: skip
    return Analysis(scene, audio, mix, sr, grid)


class PluginContract:
    plugin_cls: ClassVar[Any]
    config: ClassVar[dict[str, object]] = {"segment_scale": 1.0}

    @pytest.fixture(scope="class")
    @classmethod
    def ctx(cls) -> PluginContext:
        return PluginContext(device="cpu", cache_dir=default_cache(), config=cls.config)

    @pytest.fixture(scope="class")
    @classmethod
    def plugin(cls, ctx: PluginContext) -> Iterator[Any]:
        ready = cls.plugin_cls.availability(ctx)
        if not ready.ok:
            pytest.skip(ready.reason or "not available here")
        p = cls.plugin_cls()
        p.open(ctx)
        yield p
        p.close()

    def test_declares_identity(self) -> None:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", self.plugin_cls.id)
        assert self.plugin_cls.version and self.plugin_cls.license

    def test_downloads_are_pinned_and_mention_their_license(self, ctx: PluginContext) -> None:
        for w in self.plugin_cls.downloads(ctx):
            assert w.url.startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", w.sha256) and w.size > 0
            assert w.license or w.license_note, f"{w.name}: say so when the authors state no license"
            assert not Path(w.name).is_absolute() and ".." not in Path(w.name).parts

    def test_close_is_safe_without_open(self) -> None:
        p = self.plugin_cls()
        p.close()
        p.close()


class SeparatorContract(PluginContract):
    @pytest.mark.parametrize("channels", [1, 2])
    @pytest.mark.parametrize("rate", [44100, 48000])
    def test_stems_match_the_mix_and_the_residual_rule_holds(self, plugin: Any, ctx: PluginContext, channels: int, rate: int) -> None:
        mix = test_audio(2.0, rate, channels)
        stems = check_stems(self.plugin_cls, plugin.separate(mix, ctx), mix)
        assert stems
        assert null_test(mix.samples, stems, compute_residual(mix.samples, stems)).passed

    @pytest.mark.parametrize("frames", [1, 500, 4410])
    def test_very_short_audio(self, plugin: Any, ctx: PluginContext, frames: int) -> None:
        mix = AudioBuffer(test_audio(1).samples[:, :frames], 44100)
        check_stems(self.plugin_cls, plugin.separate(mix, ctx), mix)

    @pytest.mark.parametrize("scale", [0.5, 0.25])
    def test_smaller_segments_as_after_running_out_of_memory(self, plugin: Any, ctx: PluginContext, scale: float) -> None:
        mix = test_audio(2.0)
        check_stems(self.plugin_cls, plugin.separate(mix, replace(ctx, config={**ctx.config, "segment_scale": scale})), mix)

    def test_silence_stays_silent(self, plugin: Any, ctx: PluginContext) -> None:
        mix = AudioBuffer(np.zeros((2, 44100), np.float32), 44100)
        for name, x in check_stems(self.plugin_cls, plugin.separate(mix, ctx), mix).items():
            assert np.max(np.abs(x)) < 1e-3, name

    def test_same_input_gives_the_same_output_on_cpu(self, plugin: Any, ctx: PluginContext) -> None:
        mix = test_audio(2.0)
        a, b = plugin.separate(mix, ctx), plugin.separate(mix, ctx)
        for name in a:
            np.testing.assert_allclose(a[name].samples, b[name].samples, atol=1e-6)


class ClassifierContract(PluginContract):
    @pytest.mark.parametrize("seconds", [0.05, 0.5, 3.0])
    def test_spans_are_valid(self, plugin: Any, ctx: PluginContext, seconds: float) -> None:
        audio = test_audio(seconds)
        for s in plugin.classify(audio, ctx):
            assert s.label in self.plugin_cls.labels
            assert 0 <= s.confidence <= 1
            assert 0 <= s.start_sample < s.end_sample <= audio.samples.shape[1]

    def test_silence_does_not_crash(self, plugin: Any, ctx: PluginContext) -> None:
        plugin.classify(AudioBuffer(np.zeros((1, 44100), np.float32), 44100), ctx)


class ThemeContract(PluginContract):
    def test_tokens_are_valid(self, plugin: Any) -> None:
        assert plugin.tokens().name


class TranscriberContract(PluginContract):
    def test_code_and_weights_licenses_are_allowed(self) -> None:
        assert self.plugin_cls.license in ASR_LICENSES
        assert self.plugin_cls.weights_license in ASR_LICENSES

    def test_no_speech_regions_means_no_text(self, plugin: Any, ctx: PluginContext) -> None:
        assert list(plugin.transcribe(test_audio(1.0, 16000, 1), [], ctx)) == []


class ExporterContract(PluginContract):
    @pytest.fixture(scope="class")
    @classmethod
    def project(cls, tmp_path_factory: pytest.TempPathFactory) -> ProjectReader:
        """`sample_analysis`, saved to disk."""
        from stemsight.project import save_project

        return save_project(sample_analysis(), tmp_path_factory.mktemp("sample") / "song.stemsight")

    def test_writes_files_only_inside_dest(self, plugin: Any, ctx: PluginContext, project: Any, tmp_path: Path) -> None:
        dest = tmp_path / "export"
        dest.mkdir()
        files = list(plugin.export(project, dest, ctx))
        assert files
        for f in files:
            assert Path(f).resolve().is_relative_to(dest.resolve()) and Path(f).stat().st_size > 0
        assert project.verify() == []


class ConnectorContract(PluginContract):
    def test_stop_without_start(self, plugin: Any) -> None:
        plugin.stop()

    def test_tools_for_agents_are_described_and_strict(self, ctx: PluginContext) -> None:
        """Agents see the tools even where the plugin cannot run, so this is checked there as well."""
        from stemsight.service import SceneService

        for tool in self.plugin_cls().tools(SceneService(), ctx):
            assert re.fullmatch(r"[a-z][a-z0-9_]{2,63}", tool.name) and tool.title and len(tool.description) > 20
            assert tool.args.model_config.get("extra") == "forbid", f"{tool.name} must refuse unknown arguments"
            schema = tool.result.model_json_schema()
            assert schema["type"] == "object"
            for part in (schema, *schema.get("$defs", {}).values()):
                needed = [n for n in part.get("required", ()) if {"type": "null"} in part["properties"][n].get("anyOf", ())]
                assert not needed, f"{tool.name}: empty fields are left out of an answer, so give {', '.join(needed)} the default None"


class CommandContract(PluginContract):
    def test_has_a_name_and_help(self) -> None:
        assert re.fullmatch(r"[a-z][a-z0-9-]*", self.plugin_cls.name) and self.plugin_cls.help
