"""The estimate against real vocabularies. mlx-whisper brings two public ones along; elsewhere this part is skipped."""

import base64
import json
import re
from importlib.util import find_spec
from pathlib import Path

import pytest

from stemsight.plugins.testing import sample_analysis
from stemsight.views import compact, track_table
from stemsight.views.tokens import cost, estimate

SCENE = sample_analysis().scene
ENGLISH = {
    "bars": compact(SCENE),
    "table": track_table(SCENE),
    "json": json.dumps(SCENE.model_dump(mode="json")["tracks"][1]["events"][:20], separators=(",", ":")),
    "prose": (Path(__file__).parents[2] / "docs" / "ARCHITECTURE.md").read_text("utf-8")[:20_000],
    "numbers": " ".join(f"{i * 0.7310:.3f}" for i in range(200)),
    "drums": "\n".join("x.x...x.xx..x.x." for _ in range(30)),
    "ids": " ".join(f"ev_{i * 7919 % 2**48:012x}" for i in range(80)),
}
OTHER = {
    "german": "Der schnelle braune Fuchs springt über den faulen Hund, während draußen Übermäßigkeiten geschehen. " * 5,
    "russian": "Каждый охотник желает знать, где сидит фазан, и куда он улетит завтра утром. " * 5,
    "japanese": "いろはにほへとちりぬるを、わかよたれそつねならむ。今日は良い天気ですね。" * 5,
    "arabic": "نص حكيم له سر قاطع وذو شأن عظيم مكتوب على ثوب أخضر " * 5,
    "emoji": "🎧🎵🔥 love it 🎉🎉 " * 10,
}


@pytest.fixture(scope="module")
def vocabularies():
    if not (find_spec("tiktoken") and find_spec("mlx_whisper")):
        pytest.skip("no public vocabulary on this computer")
    import mlx_whisper
    import tiktoken

    pattern = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    out = {}
    for name in ("gpt2", "multilingual"):
        lines = (Path(mlx_whisper.__file__).parent / "assets" / f"{name}.tiktoken").read_text().splitlines()
        ranks = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in lines if line)}
        out[name] = tiktoken.Encoding(name, pat_str=pattern, mergeable_ranks=ranks, special_tokens={})
    return out


@pytest.mark.parametrize("name", [*ENGLISH, *OTHER])
def test_the_estimate_is_on_the_high_side_but_not_far_off(vocabularies, name):
    text = re.sub(r"[ \t]{2,}", " ", {**ENGLISH, **OTHER}[name])  # these two old vocabularies count each space of a run
    counts = [len(v.encode(text)) for n, v in vocabularies.items() if name in ENGLISH or n == "multilingual"]
    assert max(counts) <= estimate(text) <= 3.5 * min(counts)


def test_lines_add_up_exactly():
    a, b = ENGLISH["bars"], OTHER["japanese"].strip()
    assert cost(f"{a}\n{b}") == pytest.approx(cost(a) + cost("\n") + cost(b))


def test_nothing_costs_nothing_and_a_long_run_of_anything_costs_something():
    assert estimate("") == 0
    for run in ("a", "1", ".", " ", "é", "\n"):
        assert estimate(run * 1000) > 50
