"""How many tokens a text costs an agent, estimated on the high side.

Every model has its own vocabulary, and those of current models are not public, so no program can count exactly without
asking the provider. This counts the pieces that every such vocabulary has to split a text into, and rounds up: words by
their length, numbers by their digits, signs and other scripts almost one by one. `test_tokens.py` holds it against two
public vocabularies. It needs no download, and the same text always gives the same number.
"""

from __future__ import annotations

import re

_PIECES = re.compile(r"[A-Za-z]+|[0-9]+|\n|[ \t\r]+|[!-/:-@\[-`{-~]+|[^\x00-\x7f]+|.", re.DOTALL)
MARGIN = 1.15


def _cost(piece: str) -> float:
    first = piece[0]
    if first in " \t\r":
        return 0.0 if len(piece) == 1 else 1.0 + len(piece) // 16  # one space belongs to the next word
    if not first.isascii():
        return 0.65 * len(piece.encode())
    if first.isalpha():
        return 1.0 + (len(piece) - 1) // 4 * 0.8
    if first.isdigit():
        return (len(piece) + 1) / 2
    return 1.0 + (len(piece) - 1) * 0.5


def cost(text: str) -> float:
    """Exact sums for whole lines: the cost of two texts with a line break between them is the sum of all three."""
    return MARGIN * sum(_cost(p) for p in _PIECES.findall(text))


def estimate(text: str) -> int:
    return int(cost(text) + 0.999)
