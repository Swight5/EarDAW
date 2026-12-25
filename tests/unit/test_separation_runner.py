import numpy as np
import pytest

from stemsight.plugins import Availability, PluginUnavailable, ResourceExhausted, SeparatorPlugin, AudioBuffer
from stemsight.separation import run_separation

MIX = AudioBuffer((np.random.default_rng(0).standard_normal((2, 5000)) * 0.1).astype(np.float32), 44100)


def plugin(fn, **attrs):
    ns = dict(id="t", version="1", license="MIT", stem_roles={"drums": "drums"}, separate=lambda self, mix, ctx: fn(mix, ctx))
    return type("P", (SeparatorPlugin,), {**ns, **attrs})


def half(mix, ctx):
    return {"drums": AudioBuffer(mix.samples * 0.5, mix.sample_rate)}


def codes(out):
    return [d.code for d in out.diagnostics]


def test_a_working_separator_returns_its_stems(tmp_path):
    out = run_separation(MIX, [plugin(half)], ["cpu"], tmp_path)
    np.testing.assert_array_equal(out.stems["drums"], MIX.samples * np.float32(0.5))
    assert out.roles == {"drums": "drums"} and out.plugin_id == "t" and out.diagnostics == []


def raising(exc):
    def fn(mix, ctx):
        raise exc
    return fn


@pytest.mark.parametrize(
    "fn, code",
    [
        (raising(RuntimeError("boom")), "SEPARATOR_FAILED"),
        (raising(PluginUnavailable("no weights")), "SEPARATOR_UNAVAILABLE"),
        (lambda m, c: {"drums": AudioBuffer(m.samples * np.nan, 44100)}, "SEPARATOR_CONTRACT"),
        (lambda m, c: {"drums": AudioBuffer(m.samples[:, :-1], 44100)}, "SEPARATOR_CONTRACT"),
        (lambda m, c: {"drums": AudioBuffer(m.samples[:1], 44100)}, "SEPARATOR_CONTRACT"),
        (lambda m, c: {"drums": AudioBuffer(m.samples, 48000)}, "SEPARATOR_CONTRACT"),
        (lambda m, c: {"surprise": AudioBuffer(m.samples, 44100)}, "SEPARATOR_CONTRACT"),
        (lambda m, c: None, "SEPARATOR_CONTRACT"),
    ],
)
def test_a_bad_separator_becomes_a_diagnostic_and_the_next_one_runs(tmp_path, fn, code):
    out = run_separation(MIX, [plugin(fn), plugin(half, id="backup")], ["cpu"], tmp_path)
    assert out.plugin_id == "backup" and codes(out) == [code]


def test_when_everything_fails_no_stems_are_claimed(tmp_path):
    out = run_separation(MIX, [plugin(raising(ValueError("x")))], ["cpu"], tmp_path)
    assert out.stems == {} and out.plugin_id is None
    assert codes(out) == ["SEPARATOR_FAILED", "NO_SEPARATION"]


def test_unavailable_plugin_is_skipped_without_running(tmp_path):
    p = plugin(raising(AssertionError("must not run")), availability=classmethod(lambda cls, ctx: Availability(False, "needs torch")))
    out = run_separation(MIX, [p, plugin(half)], ["cpu"], tmp_path)
    assert codes(out) == ["SEPARATOR_UNAVAILABLE"] and "needs torch" in out.diagnostics[0].message


def test_out_of_memory_retries_smaller_then_moves_to_the_next_device(tmp_path):
    seen = []

    def fn(mix, ctx):
        seen.append((ctx.device, ctx.config["segment_scale"]))
        if ctx.device == "mps":
            raise ResourceExhausted("oom")
        return half(mix, ctx)

    out = run_separation(MIX, [plugin(fn)], ["mps", "cpu"], tmp_path)
    assert seen == [("mps", 1.0), ("mps", 0.5), ("mps", 0.25), ("cpu", 1.0)]
    assert out.device == "cpu" and codes(out) == ["SEPARATOR_OOM"] * 3


def test_plugin_is_closed_even_when_it_crashes(tmp_path):
    closed = []
    run_separation(MIX, [plugin(raising(RuntimeError()), close=lambda self: closed.append(1))], ["cpu"], tmp_path)
    assert closed == [1]


def test_the_plugin_cannot_modify_the_original(tmp_path):
    before = MIX.samples.copy()

    def vandal(mix, ctx):
        mix.samples[:] = 0
        return {}

    out = run_separation(MIX, [plugin(vandal)], ["cpu"], tmp_path)
    np.testing.assert_array_equal(MIX.samples, before)
    assert codes(out)[0] == "SEPARATOR_FAILED"
