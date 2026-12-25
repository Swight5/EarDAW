"""Contract tests for plugin authors.

    from stemsight.plugins.testing import SeparatorContract, load_plugin

    class TestMyPlugin(SeparatorContract):
        plugin_cls = load_plugin(__file__)
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from stemsight.audit.residual import compute_residual, null_test
from stemsight.models.weights import default_cache
from stemsight.separation import check_stems

from .base import AudioBuffer, PluginContext
from .registry import load_folder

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
    """Provide a `project` fixture, or use the one in tests/conftest.py."""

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


class CommandContract(PluginContract):
    def test_has_a_name_and_help(self) -> None:
        assert re.fullmatch(r"[a-z][a-z0-9-]*", self.plugin_cls.name) and self.plugin_cls.help
