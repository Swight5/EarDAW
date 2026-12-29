"""The residual rule: named stems plus the residual always rebuild the original mix."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

TOLERANCE = 2.0**-22  # about -132 dBFS, for audio within full scale


@dataclass(frozen=True, slots=True)
class NullTest:
    peak_error: float
    tolerance: float
    passed: bool


@dataclass(frozen=True, slots=True)
class EnergyShares:
    mix_energy: float
    per_stem_energy: dict[str, float]
    per_stem_pct: dict[str, float | None]
    residual_pct: float | None
    residual_to_mix_db: float | None


class Stems(Mapping[str, np.ndarray]):
    """Audio that is loaded when it is asked for and not kept, because all tracks of a long recording may not fit into memory."""

    def __init__(self, names: Sequence[str], load: Callable[[str], np.ndarray]):
        self.names, self.load = names, load

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.names:
            raise KeyError(name)
        return self.load(name)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


def _sum(mix: np.ndarray, stems: Mapping[str, np.ndarray]) -> np.ndarray:
    total = np.zeros(mix.shape, np.float64)
    for name, s in stems.items():
        if s.shape != mix.shape:
            raise ValueError(f"stem {name!r} has shape {s.shape}, mix has shape {mix.shape}")
        if not np.isfinite(s).all():
            raise ValueError(f"stem {name!r} has non-finite samples")
        total += s
    return total


def compute_residual(mix: np.ndarray, stems: Mapping[str, np.ndarray]) -> np.ndarray:
    """`mix - sum(stems)` in float64, rounded once to float32. Inputs are (channels, frames)."""
    return (mix.astype(np.float64) - _sum(mix, stems)).astype(np.float32)


def null_test(mix: np.ndarray, stems: Mapping[str, np.ndarray], residual: np.ndarray) -> NullTest:
    """Float32 precision is relative, so the tolerance grows with audio hotter than full scale."""
    err = _sum(mix, stems)
    if residual.shape != mix.shape or not np.isfinite(residual).all():
        raise ValueError(f"the residual has shape {residual.shape} for a mix of {mix.shape}, or samples that are not finite")
    err += residual
    err -= mix
    peak = float(max(err.max(), -err.min())) if err.size else 0.0
    loudest = max((float(np.max(np.abs(x))) for x in (mix, residual) if x.size), default=0.0)
    tolerance = TOLERANCE * max(1.0, loudest)
    return NullTest(peak, tolerance, peak <= tolerance)


def energy_shares(mix: np.ndarray, stems: Mapping[str, np.ndarray], residual: np.ndarray) -> EnergyShares:
    """Projection of each part onto the mix. By linearity the shares sum to exactly 100%."""
    x = mix.astype(np.float64).ravel()
    ex = float(x @ x)
    energy, pct = {}, {}
    for name, s in stems.items():
        v = s.astype(np.float64).ravel()
        energy[name] = float(v @ v)
        pct[name] = 100 * float(v @ x) / ex if ex else None
    r = residual.astype(np.float64).ravel()
    er = float(r @ r)
    return EnergyShares(
        ex,
        energy,
        pct,
        100 * float(r @ x) / ex if ex else None,
        10 * float(np.log10(er / ex)) if ex and er else None,
    )
