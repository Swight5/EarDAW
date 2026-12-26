"""AudioSet's 527 sound names (CC BY 4.0) and the groups StemSight sorts them into. Free of heavy imports."""

from __future__ import annotations

from pathlib import Path

LABELS = tuple((Path(__file__).parent / "data" / "audioset_labels.txt").read_text("utf-8").splitlines())
GROUPS = {
    "voice": [*range(0, 38), 254, 255],
    "music": [i for i in range(137, 283) if not 200 <= i <= 207],  # bells and chimes can be plain sounds
}
VAGUE = frozenset([*range(504, 513), 500, 518, 519, 524, 525, 526])  # "Sound effect", "Silence", "Echo"...
# Who is speaking: a small tagger takes a person reading aloud for a machine, and guesses sex and age as readily.
# Wrong guesses about people do harm, so StemSight reports what it heard and leaves out who it might be.
WHO = {
    "Male speech, man speaking": "Speech",
    "Female speech, woman speaking": "Speech",
    "Child speech, kid speaking": "Speech",
    "Speech synthesizer": "Speech",
    "Male singing": "Singing",
    "Female singing": "Singing",
    "Child singing": "Singing",
    "Synthetic singing": "Singing",
}
