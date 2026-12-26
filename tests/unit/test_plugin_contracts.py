"""The test template that plugin authors get must turn red for a plugin that breaks the rules."""

import pytest

import stemsight.plugins.testing  # noqa: F401  (loads NumPy, which cannot be loaded again inside pytester)

pytest_plugins = ["pytester"]

SEPARATOR = """
import numpy as np
from stemsight.plugins import AudioBuffer, SeparatorPlugin
from stemsight.plugins.testing import SeparatorContract

class Halves(SeparatorPlugin):
    id, version, license, method = "halves", "1.0.0", "MIT", "dsp"
    stem_roles = {"left_half": "other", "right_half": "other"}

    def separate(self, mix, ctx):
        x = mix.samples * 0.5
        return {name: AudioBuffer(STEM, mix.sample_rate) for name in self.stem_roles}

class TestPlugin(SeparatorContract):
    plugin_cls = Halves
"""

CLASSIFIER = """
from stemsight.models.weights import Weight
from stemsight.plugins import ClassifierPlugin, TagSpan
from stemsight.plugins.testing import ClassifierContract

class Bells(ClassifierPlugin):
    id, version, license, labels = "bells", "1.0.0", "MIT", ("Bell",)

    @classmethod
    def downloads(cls, ctx):
        return DOWNLOADS

    def classify(self, audio, ctx):
        n = audio.samples.shape[1]
        return [SPAN]

class TestPlugin(ClassifierContract):
    plugin_cls = Bells
"""

SPAN = "TagSpan('Bell', 0.5, 0, n)"


def outcome(pytester, source, **parts):
    for name, text in parts.items():
        source = source.replace(name, text)
    pytester.makepyfile(source)
    result = pytester.runpytest_inprocess("-p", "no:cacheprovider")
    counts = result.parseoutcomes()
    assert not counts.get("error") and not counts.get("errors")
    return counts.get("passed", 0), counts.get("failed", 0), "\n".join(result.outlines)


@pytest.mark.parametrize(
    "source, parts",
    [(SEPARATOR, {"STEM": "x"}), (SEPARATOR, {"STEM": "x.astype(np.float64)"}), (CLASSIFIER, {"SPAN": SPAN, "DOWNLOADS": "[]"})],
)
def test_a_correct_plugin_passes(pytester, source, parts):
    passed, failed, _ = outcome(pytester, source, **parts)
    assert passed >= 6 and failed == 0


@pytest.mark.parametrize("stem", ["x[:, :-1]", "np.where(np.arange(x.shape[1]) == 0, np.nan, x).astype(np.float32)", "x.T", "x + np.random.rand() * 0.01"])
def test_wrong_stems_fail(pytester, stem):
    assert outcome(pytester, SEPARATOR, STEM=stem)[1] >= 1


@pytest.mark.parametrize("span", ["TagSpan('Whistle', 0.5, 0, n)", "TagSpan('Bell', 1.5, 0, n)", "TagSpan('Bell', 0.5, 0, n + 1)", "TagSpan('Bell', 0.5, 3, 3)"])
def test_wrong_spans_fail(pytester, span):
    assert outcome(pytester, CLASSIFIER, SPAN=span, DOWNLOADS="[]")[1] >= 1


@pytest.mark.parametrize(
    "weight, ok",
    [
        ("Weight('m.bin', 'https://example.org/v1/m.bin', 'a' * 64, 10, 'MIT', 'By me.')", True),
        ("Weight('m.bin', 'https://example.org/v1/m.bin', 'a' * 64, 10, None, 'The authors state no license.')", True),
        ("Weight('m.bin', 'http://example.org/v1/m.bin', 'a' * 64, 10, 'MIT', '')", False),
        ("Weight('m.bin', 'https://example.org/v1/m.bin', '', 10, 'MIT', '')", False),
        ("Weight('m.bin', 'https://example.org/v1/m.bin', 'a' * 64, 0, 'MIT', '')", False),
        ("Weight('m.bin', 'https://example.org/v1/m.bin', 'a' * 64, 10, None, '')", False),
        ("Weight('../m.bin', 'https://example.org/v1/m.bin', 'a' * 64, 10, 'MIT', '')", False),
    ],
)
def test_downloads_are_pinned_and_say_something_about_their_license(pytester, weight, ok):
    _, failed, text = outcome(pytester, CLASSIFIER, SPAN=SPAN, DOWNLOADS=f"[{weight}]")
    assert failed == (0 if ok else 1)
    assert ok or "test_downloads_are_pinned_and_mention_their_license" in text
