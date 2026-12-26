"""AudioSet's 527 sound names (CC BY 4.0) and the groups StemSight sorts them into. Free of heavy imports."""

from __future__ import annotations

from pathlib import Path

LABELS = tuple((Path(__file__).parent / "data" / "audioset_labels.txt").read_text("utf-8").splitlines())
GROUPS = {
    "voice": [*range(0, 38), 254, 255],
    "music": [i for i in range(137, 283) if not 200 <= i <= 207],  # bells and chimes can be plain sounds
}
VAGUE = frozenset([*range(504, 513), 500, 518, 519, 524, 525, 526])  # "Sound effect", "Silence", "Echo"...
