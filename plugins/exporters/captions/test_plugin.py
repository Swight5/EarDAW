import re

import pytest

from stemsight.plugins import PluginError
from stemsight.plugins.testing import ExporterContract, load_plugin, sample_analysis
from stemsight.project import save_project
from stemsight.schema import Word


def with_words(words, tmp_path, **changes):
    a = sample_analysis()
    sr = a.scene.meta.sample_rate
    for t in a.scene.tracks:
        for i, e in enumerate(t.events):
            if e.type == "speech":
                said = [Word(text=w, start_sample=int(s * sr), end_sample=int(x * sr), start_sec=s, end_sec=x, timing="model", confidence=0.9) for w, s, x in words]
                t.events[i] = e.model_copy(update={"words": said, "text": " ".join(w for w, *_ in words), **changes})
    return save_project(a, tmp_path / "p")


def seconds(text):
    return [int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000 for h, m, s, ms in re.findall(r"(\d\d):(\d\d):(\d\d)[,.](\d{3})", text)]


class TestCaptions(ExporterContract):
    plugin_cls = load_plugin(__file__)

    def test_srt(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        assert (tmp_path / "captions.srt").read_text() == "1\n00:00:00,500 --> 00:00:03,800\nhey now we are home\n"

    def test_vtt_lights_up_word_by_word(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        text = (tmp_path / "captions.vtt").read_text()
        assert text.startswith("WEBVTT\n\n") and "00:00:00.500 --> 00:00:03.800\nhey <00:00:01.000>now <00:00:02.000>we <00:00:02.500>are <00:00:03.000>home\n" in text

    def test_one_cue_for_each_word(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        cues = (tmp_path / "words.srt").read_text().split("\n\n")
        assert [c.splitlines()[2] for c in cues] == ["hey", "now", "we", "are", "home"] and "00:00:01,000 --> 00:00:01,400" in cues[1]

    def test_long_talk_is_split_where_it_can_be_read(self, plugin, ctx, tmp_path):
        words = [(f"word{i}" + ("." if i == 5 else ""), i * 0.2, i * 0.2 + 0.18) for i in range(35)]
        plugin.export(with_words(words, tmp_path), tmp_path, ctx)
        cues = [c.splitlines() for c in (tmp_path / "captions.srt").read_text().split("\n\n")]
        assert all(len(line) <= 42 for c in cues for line in c[2:]) and max(len(c) for c in cues) <= 4
        assert cues[0][-1].endswith("word5.")
        times = [seconds(c[1]) for c in cues]
        assert all(a < b for a, b in times) and all(x[1] <= y[0] for x, y in zip(times, times[1:], strict=False))
        assert " ".join(" ".join(c[2:]) for c in cues) == " ".join(w for w, *_ in words)

    def test_a_pause_begins_a_new_cue(self, plugin, ctx, tmp_path):
        plugin.export(with_words([("one", 0.5, 0.8), ("two", 3.5, 3.9)], tmp_path), tmp_path, ctx)
        assert (tmp_path / "captions.srt").read_text().count("-->") == 2

    def test_nothing_that_was_said_can_break_the_file(self, plugin, ctx, tmp_path):
        words = [("<script>alert(1)</script>", 0.5, 0.8), ("a\n\n2\n00:00:00,000", 0.9, 1.0), ("-->", 1.1, 1.2), ("{\\an8}", 1.25, 1.3), ("&amp;", 1.3, 1.4)]
        plugin.export(with_words(words, tmp_path), tmp_path, ctx)
        vtt, srt = (tmp_path / "captions.vtt").read_text(), (tmp_path / "captions.srt").read_text()
        body = vtt.split("\n\n")[-1].split("\n", 1)[1]
        assert "<script" not in vtt and "&lt;script&gt;" in vtt and "&amp;amp;" in vtt and "-->" not in body
        assert "<" not in srt and "{" not in srt and srt.count("-->") == 1 and srt.count("\n\n") == 0

    def test_words_without_length_or_order_still_give_valid_cues(self, plugin, ctx, tmp_path):
        plugin.export(with_words([("b", 2.0, 2.0), ("a", 1.0, 1.0)], tmp_path), tmp_path, ctx)
        for name in ("captions.srt", "captions.vtt", "words.srt"):
            t = seconds("\n".join(line for line in (tmp_path / name).read_text().splitlines() if "-->" in line))
            assert t == sorted(t) and all(a < b for a, b in zip(t[::2], t[1::2], strict=True))

    @pytest.mark.parametrize("changes", [{"is_final": False}, {"status": "draft"}])
    def test_guesses_are_not_captions(self, plugin, ctx, tmp_path, changes):
        with pytest.raises(PluginError, match="no finished words"):
            plugin.export(with_words([("maybe", 1, 2)], tmp_path, **changes), tmp_path, ctx)
