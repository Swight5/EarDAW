"""Runs separators behind a safety net. If all of them fail, the whole mix stays in the residual."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

from stemsight.plugins import (
    AudioBuffer,
    ContractViolation,
    PluginContext,
    PluginUnavailable,
    ResourceExhausted,
    SeparatorPlugin,
)
from stemsight.plugins.base import Device
from stemsight.schema import Diagnostic, Severity

SEGMENT_SCALES = (1.0, 0.5, 0.25)


@dataclass
class SeparationOutcome:
    stems: dict[str, np.ndarray] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    plugin_id: str | None = None
    plugin: type[SeparatorPlugin] | None = None
    device: Device = "cpu"
    diagnostics: list[Diagnostic] = field(default_factory=list)


def check_stems(plugin: type[SeparatorPlugin], result: object, mix: AudioBuffer) -> dict[str, np.ndarray]:
    if not isinstance(result, Mapping):
        raise ContractViolation(f"separate() returned {type(result).__name__}, expected a mapping of stems")
    out: dict[str, np.ndarray] = {}
    for name, buf in result.items():
        if name not in plugin.stem_roles:
            raise ContractViolation(f"stem {name!r} is not declared in stem_roles")
        if buf.sample_rate != mix.sample_rate:
            raise ContractViolation(f"stem {name!r} is at {buf.sample_rate} Hz, the mix is at {mix.sample_rate} Hz")
        if buf.samples.shape != mix.samples.shape:
            raise ContractViolation(f"stem {name!r} has shape {buf.samples.shape}, the mix has {mix.samples.shape}")
        x = np.asarray(buf.samples, np.float32)
        if not np.isfinite(x).all():
            raise ContractViolation(f"stem {name!r} has non-finite samples")
        out[name] = x
    return out


def run_separation(
    mix: AudioBuffer,
    plugins: Sequence[type[SeparatorPlugin]],
    devices: Sequence[Device],
    cache_dir: Path,
    config: Mapping[str, object] | None = None,
    progress: Callable[[float], None] = lambda _: None,
) -> SeparationOutcome:
    """Try plugins in order. On memory errors: smaller segments, then the next device, then the next plugin."""
    out = SeparationOutcome()

    def note(severity: Severity, code: str, message: str) -> None:
        out.diagnostics.append(Diagnostic(severity=severity, code=code, stage="separation", message=message))

    guarded = mix.samples.view()
    guarded.flags.writeable = False
    safe_mix = AudioBuffer(guarded, mix.sample_rate, mix.start_sample)

    for cls in plugins:
        for device, scale in product(devices, SEGMENT_SCALES):
            ctx = PluginContext(device=device, cache_dir=cache_dir, config={**(config or {}), "segment_scale": scale}, progress=progress)
            plugin: SeparatorPlugin | None = None
            try:
                ready = cls.availability(ctx)
                if not ready.ok:
                    raise PluginUnavailable(ready.reason or "not available")
                plugin = cls()
                plugin.open(ctx)
                stems = check_stems(cls, plugin.separate(safe_mix, ctx), mix)
            except (ResourceExhausted, MemoryError) as e:
                note("warning", "SEPARATOR_OOM", f"{cls.id} ran out of memory on {device} at segment scale {scale}: {e}")
                continue
            except PluginUnavailable as e:
                note("warning", "SEPARATOR_UNAVAILABLE", f"{cls.id}: {e}")
                break
            except ContractViolation as e:
                note("error", "SEPARATOR_CONTRACT", f"{cls.id} broke its contract: {e}")
                break
            except Exception as e:  # third-party code may fail in any way
                note("error", "SEPARATOR_FAILED", f"{cls.id} crashed: {type(e).__name__}: {e}")
                break
            finally:
                if plugin is not None:
                    _close(plugin, note)
            out.stems, out.plugin_id, out.plugin, out.device = stems, cls.id, cls, device
            out.roles = {name: cls.stem_roles[name] for name in stems}
            return out
    note("error", "NO_SEPARATION", "no separator succeeded; the whole mix is kept in the residual track")
    return out


def _close(plugin: SeparatorPlugin, note: Callable[[Severity, str, str], None]) -> None:
    try:
        plugin.close()
    except Exception as e:
        note("warning", "PLUGIN_CLOSE_FAILED", f"{plugin.id}: {type(e).__name__}: {e}")
