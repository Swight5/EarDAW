import numpy as np
import pytest

from stemsight.plugins import AudioBuffer
from stemsight.plugins.asr import RATE, RawSegment, RawWord, transcribe_regions

SR = 44100


class Recorder:
    """Stands in for a speech model: reports one word per loud stretch and remembers what it was given."""

    def __init__(self, language="en"):
        self.clips, self.languages, self.language = [], [], language

    def __call__(self, clip, language):
        self.clips.append(clip)
        self.languages.append(language)
        loud = np.flatnonzero(np.abs(clip) > 0.1)
        groups = np.split(loud, np.flatnonzero(np.diff(loud) > 0.2 * RATE) + 1) if len(loud) else []
        words = [RawWord(f" w{i}", g[0] / RATE, g[-1] / RATE, 0.9) for i, g in enumerate(groups)]
        end = words[-1].end if words else 0.0
        return [RawSegment("".join(w.text for w in words), 0.0, end, words, 0.8)], self.language


def beeps(times, sec, channels=1):
    x = np.zeros((channels, int(sec * SR)), np.float32)
    for t in times:
        i = int(t * SR)
        x[:, i : i + SR // 4] = 0.5 * np.sin(np.arange(SR // 4) * 0.1)
    return AudioBuffer(x, SR)


def spans(*pairs):
    return [(int(a * SR), int(b * SR)) for a, b in pairs]


def test_times_refer_to_the_original_audio():
    out = transcribe_regions(beeps([10.0, 11.0], 15, channels=2), spans((9.8, 11.6)), Recorder())
    words = [w for s in out for w in s.words]
    assert [round(w.start_sample / SR, 1) for w in words] == [10.0, 11.0]
    assert [w.text for w in words] == ["w0", "w1"] and out[0].text == "w0 w1" and out[0].language == "en"


def test_nearby_regions_share_one_model_call():
    run = Recorder()
    transcribe_regions(beeps([1, 3, 5], 8), spans((0.9, 1.4), (2.9, 3.4), (4.9, 5.4)), run)
    assert len(run.clips) == 1


def test_far_or_long_regions_are_split():
    run = Recorder()
    transcribe_regions(beeps([1, 40], 60), spans((0.9, 1.4), (39.9, 40.4)), run)
    assert len(run.clips) == 2


def test_sound_between_regions_is_never_heard():
    run = Recorder()
    out = transcribe_regions(beeps([1, 2, 3], 5), spans((0.9, 1.5), (2.9, 3.5)), run)
    assert [round(w.start_sample / SR) for s in out for w in s.words] == [1, 3]


def test_the_longest_region_decides_the_language():
    run = Recorder("es")
    transcribe_regions(beeps([1, 40, 80], 90), spans((0.9, 1.4), (39.0, 45.0), (79.9, 80.4)), run)
    assert run.languages == [None, "es", "es"] and len(run.clips[0]) > 5 * RATE


def test_a_given_language_is_respected():
    run = Recorder()
    transcribe_regions(beeps([1], 3), spans((0.9, 1.4)), run, "fr")
    assert run.languages == ["fr"]


@pytest.mark.parametrize("regions", [[], [(0, 0)], [(5 * SR, 6 * SR)]])
def test_empty_or_outside_regions(regions):
    run = Recorder()
    assert transcribe_regions(beeps([1], 2), regions, run) == [] and run.clips == []


def test_words_never_run_backwards_or_leave_the_audio():
    def odd(clip, language):
        return [RawSegment(" a b", 0, 9, [RawWord(" a", 0.5, 0.4, 0.5), RawWord(" b", 1.0, 99, 0.5), RawWord("  ", 1, 2, 0.5)], 0.5)], "en"

    (s,) = transcribe_regions(beeps([0.5], 2), spans((0, 2)), odd)
    assert [w.text for w in s.words] == ["a", "b"]
    assert all(0 <= w.start_sample <= w.end_sample <= 2 * SR for w in s.words)
