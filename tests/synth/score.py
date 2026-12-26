"""Scoring against ground truth, using the usual music-transcription rules."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

Item = tuple[float, Hashable]  # (time in seconds, label)


def match(est: Sequence[Item], truth: Sequence[Item], tol: float = 0.05) -> list[tuple[int, int]]:
    """Pairs of (estimate, truth) with the same label within `tol`, closest pairs first, each used once."""
    pairs = sorted(
        (abs(e[0] - t[0]), i, j) for i, e in enumerate(est) for j, t in enumerate(truth) if e[1] == t[1] and abs(e[0] - t[0]) <= tol
    )
    used_e, used_t, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_e and j not in used_t:
            used_e.add(i)
            used_t.add(j)
            out.append((i, j))
    return out


def f1(est: Sequence[Item], truth: Sequence[Item], tol: float = 0.05) -> float:
    if not est and not truth:
        return 1.0
    return 2 * len(match(est, truth, tol)) / (len(est) + len(truth))


def macro_f1(est: Sequence[Item], truth: Sequence[Item], tol: float = 0.05) -> float:
    """Average F1 over the labels that really occur, so rare ones count as much as common ones."""
    labels = {t[1] for t in truth}
    return sum(f1([e for e in est if e[1] == k], [t for t in truth if t[1] == k], tol) for k in labels) / len(labels)
