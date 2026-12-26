"""Every check must find its planted fault at the right time and leave clean audio alone."""

import numpy as np
import pytest

from stemsight.audit.critique import CHECKS, Limits, critique, narrow
from stemsight.dsp.drums import DrumHit
from stemsight.engine.events import Clock, drum_event
from stemsight.schema import Beat, SpeechEvent, Track, event_id, validate_critique
from tests.synth.audio import DRUMS, SR, place, song, stereo, tone
from tests.unit.factories import minimal_scene

SEC = 16


def beats(bpms):
    """A beat list whose tempo follows `bpms`, one value per beat."""
    t, out = 0.0, []
    for i, bpm in enumerate(bpms):
        out.append(Beat(sample=round(t * SR), bar=i // 4 + 1, beat=i % 4 + 1, local_bpm=float(bpm), confidence=0.9))
        t += 60 / bpm
    return out


def speech(start, end):
    """What the pipeline puts on the vocals track where it hears somebody sing or talk."""
    t = Clock(SR, SEC * SR, None).span(start, end)
    return SpeechEvent(id=event_id("speech", start), **t, confidence=0.9, source="whisper", text="la", transcribed_from="vocals_stem")


def report(mix, stems=None, kicks=(), tempo=None, method="neural", sung=(), **kw):
    scene = minimal_scene()
    stems = stems or {}
    clock = Clock(SR, mix.shape[1], None)
    scene.meta.duration_samples, scene.meta.duration_sec, scene.meta.sample_rate = mix.shape[1], mix.shape[1] / SR, SR
    scene.meta.channels = mix.shape[0]
    scene.tracks = [Track(name=k, role=k, stem_audio_path=f"stems/{k}.wav", stem_method=method) for k in stems] + [scene.tracks[-1]]
    for t in scene.tracks:
        if t.name == "drums":
            t.events = [drum_event(clock, "drums", DrumHit(at, at + 0.1, "kick", 100, 0.9)) for at in kicks]
        if t.name == "vocals":
            t.events = [speech(a, b) for a, b in sung]
    if tempo is not None:
        scene.beat_grid, scene.meta.bpm, scene.meta.bpm_confidence = beats(tempo), float(np.median(tempo)), 0.9
    r = critique(scene, mix, stems, **kw)
    validate_critique(r)
    return r


def found(r, check):
    return [f for f in r.findings if f.check == check]


def skipped(r):
    return {s.check: s.reason for s in r.skipped_checks}


@pytest.fixture(scope="module")
def tune():
    return song(120, sfx_at=None)


def test_a_clean_mix_has_no_findings(tune):
    stems = {"drums": tune.stems["drums"], "bass": tune.stems["bass"], "chords_harmony": tune.stems["other"]}
    r = report(0.5 * tune.audio, {k: 0.5 * v for k, v in stems.items()}, tempo=[120] * 32)
    assert r.findings == [] and set(skipped(r)) == {"masking", "buried_vocals"}  # no kicks listed, no voice


class TestClipping:
    def test_flat_tops_are_found_where_they_are(self, tune):
        x = 0.4 * tune.audio / np.max(np.abs(tune.audio))
        a, b = int(4.0 * SR), int(6.0 * SR)
        x[:, a:b] = np.clip(4 * x[:, a:b], -0.7, 0.7)
        hits = found(report(x), "clipping")
        assert hits and all(3.9 < f.start_sec and f.end_sec < 6.1 for f in hits)
        assert hits[0].measured >= 3 and hits[0].unit == "samples" and hits[0].severity == "error"

    def test_turning_a_clipped_file_down_does_not_hide_it(self, tune):
        x = np.clip(3 * tune.audio / np.max(np.abs(tune.audio)), -1, 1) * 0.3
        assert found(report(x), "clipping")

    @pytest.mark.parametrize("hz", [30, 55, 110, 1000])
    def test_a_loud_16_bit_sine_is_not_clipped(self, hz):
        x = np.round(0.99 * np.sin(2 * np.pi * hz * np.arange(3 * SR) / SR) * 32767) / 32768
        assert not found(report(stereo(x)), "clipping")


class TestTruePeak:
    @pytest.mark.parametrize("amplitude, severity", [(0.6, None), (0.95, "warning"), (1.2, "error")])
    def test_levels_near_full_scale(self, amplitude, severity):
        x = np.zeros(4 * SR)
        place(x, amplitude * np.sin(2 * np.pi * 997 * np.arange(SR // 2) / SR) * np.hanning(SR // 2), 2.0)
        hits = found(report(stereo(x)), "true_peak")
        assert [f.severity for f in hits] == ([severity] if severity else [])
        if hits:
            assert 2.0 < hits[0].start_sec < 2.5 and hits[0].unit == "dBTP"

    def test_peaks_between_samples_count(self):
        """A quarter-rate sine sampled off its peaks reads 3 dB too low on a sample meter."""
        x = 0.8 * np.sin(np.pi / 2 * np.arange(2 * SR) + np.pi / 4) * np.sqrt(2) * np.sqrt(2)
        assert np.max(np.abs(x)) < 1.14
        (f,) = found(report(stereo(0.7 * x)), "true_peak")
        assert f.measured == pytest.approx(20 * np.log10(0.7 * 1.6), abs=0.3) and f.severity == "error"


def kick_and_bass(bass_midi, level):
    kick, bass, times = np.zeros(SEC * SR), np.zeros(SEC * SR), [i * 0.5 for i in range(2 * SEC - 1)]
    for t in times:
        place(kick, 0.4 * DRUMS["kick"](), t)
        place(bass, tone(bass_midi, 0.45, level, 3), t)
    return stereo(kick), stereo(bass), times


class TestMasking:
    def test_a_bass_on_top_of_the_kick(self):
        kick, bass, times = kick_and_bass(36, 0.15)
        r = report(kick + bass, {"drums": kick, "bass": bass}, kicks=times, tempo=[120] * 32)
        (f,) = found(r, "masking")
        assert f.measured > 0.5 and sorted(f.tracks) == ["bass", "drums"] and "Hz" in f.summary
        assert f.start_sec == pytest.approx(0, abs=0.6) and f.end_sec > SEC - 2 and (f.bar_start, f.bar_end) == (1, 8)

    def test_a_bass_an_octave_above_leaves_room(self):
        kick, bass, times = kick_and_bass(48, 0.15)
        assert not found(report(kick + bass, {"drums": kick, "bass": bass}, kicks=times), "masking")

    def test_rough_stems_lower_the_confidence(self):
        kick, bass, times = kick_and_bass(36, 0.15)
        a, b = (found(report(kick + bass, {"drums": kick, "bass": bass}, kicks=times, method=m), "masking")[0] for m in ("neural", "dsp"))
        assert b.confidence < a.confidence < 1
        assert "rough estimate" in b.summary and "rough" not in a.summary, "the text alone must not sound more certain than it is"


class TestHum:
    @pytest.mark.parametrize("mains", [50, 60])
    def test_mains_hum_under_music(self, tune, mains):
        t = np.arange(tune.audio.shape[1]) / SR
        hum = 0.01 * sum(np.sin(2 * np.pi * mains * k * t + k) / k for k in (1, 2, 3, 5))
        quiet = 0.05 * tune.stems["other"]
        (f,) = found(report(quiet + stereo(hum)), "hum")
        assert f"{mains} Hz" in f.summary and f.end_sec - f.start_sec > 12 and f.measured > 12

    def test_only_where_it_hums(self):
        x = 0.001 * np.random.default_rng(0).standard_normal(20 * SR)
        t = np.arange(8 * SR) / SR
        place(x, 0.02 * sum(np.sin(2 * np.pi * 50 * k * t) / k for k in (1, 2, 3)), 6.0)
        (f,) = found(report(stereo(x)), "hum")
        assert f.start_sec == pytest.approx(6, abs=1.1) and f.end_sec == pytest.approx(14, abs=1.1)

    @pytest.mark.parametrize("midi", [31, 32, 34, 35])
    def test_a_low_bass_note_beside_the_mains_frequency_is_no_hum(self, midi):
        assert not found(report(stereo(tone(midi, 12, 0.3, 6))), "hum")

    def test_short_recordings_are_skipped(self):
        assert "4 seconds" in skipped(report(stereo(tone(60, 2, 0.1))))["hum"]


class TestPhase:
    def test_a_flipped_channel(self, tune):
        x = 0.5 * tune.audio.copy()
        x[1, 5 * SR : 9 * SR] *= -1
        (f,) = found(report(x), "phase")
        assert (f.start_sec, f.end_sec) == (pytest.approx(5, abs=0.4), pytest.approx(9, abs=0.4))
        assert f.measured < -0.9 and f.severity == "error"

    def test_the_track_behind_it_is_named(self, tune):
        pad = 0.6 * tune.stems["other"].copy()
        pad[1] *= -1
        bass = 0.2 * tune.stems["bass"]
        hits = found(report(pad + bass, {"chords_harmony": pad, "bass": bass}), "phase")
        assert hits and all(f.tracks == ["chords_harmony"] for f in hits)

    def test_wide_but_healthy_stereo(self):
        a, b = np.random.default_rng(0).standard_normal((2, 6 * SR)) * 0.1
        assert not found(report(np.stack([a + 0.5 * b, a - 0.5 * b]).astype(np.float32)), "phase")

    def test_mono_is_skipped(self, tune):
        assert "stereo" in skipped(report(0.5 * tune.audio[:1]))["phase"]


class TestTempoDrift:
    def test_speeding_up(self, tune):
        (f,) = found(report(0.5 * tune.audio, tempo=np.linspace(118, 124, 32)), "tempo_drift")
        assert f.measured == pytest.approx(5, abs=0.7) and "118" in f.summary and "124" in f.summary

    @pytest.mark.parametrize("wobble", [0, 1.0])
    def test_steady_or_human_time_is_fine(self, tune, wobble):
        tempo = 120 + wobble * np.random.default_rng(0).standard_normal(32)
        assert not found(report(0.5 * tune.audio, tempo=tempo), "tempo_drift")

    def test_no_beat_is_skipped(self, tune):
        assert "beat" in skipped(report(0.5 * tune.audio))["tempo_drift"]


class TestBuriedVocals:
    def mix(self, vocal_db):
        rng = np.random.default_rng(0)
        band = np.abs(np.fft.rfftfreq(SEC * SR, 1 / SR) - 2500) < 1500
        backing, voice = (np.fft.irfft(np.fft.rfft(rng.standard_normal(SEC * SR)) * band) for _ in range(2))
        voice[: 4 * SR] = voice[12 * SR :] = 0
        return stereo(0.2 * backing), stereo(0.2 * voice * 10 ** (vocal_db / 20))

    def test_a_voice_far_below_the_band(self):
        band, voice = self.mix(-12)
        (f,) = found(report(band + voice, {"chords_harmony": band, "vocals": voice}, sung=[(4, 8), (8.5, 12)]), "buried_vocals")
        assert f.measured == pytest.approx(-12, abs=1.5) and (f.start_sec, f.end_sec) == (pytest.approx(4, abs=0.5), pytest.approx(12, abs=0.5))
        assert f.tracks == ["vocals"]

    def test_a_voice_as_loud_as_the_band(self):
        band, voice = self.mix(0)
        r = report(band + voice, {"chords_harmony": band, "vocals": voice}, sung=[(4, 12)])
        assert not found(r, "buried_vocals") and "buried_vocals" not in skipped(r)

    def test_an_instrument_leaking_into_the_vocal_track_is_no_voice(self):
        band, leak = self.mix(-30)
        assert "no voice" in skipped(report(band + leak, {"chords_harmony": band, "vocals": leak}))["buried_vocals"]

    def test_without_a_vocal_stem_it_says_what_to_do(self, tune):
        assert "deep" in skipped(report(0.5 * tune.audio))["buried_vocals"]


class TestReport:
    def test_only_the_requested_checks_run(self, tune):
        r = report(0.5 * tune.audio, checks=["hum", "phase"])
        assert r.findings == [] and r.skipped_checks == []
        with pytest.raises(ValueError, match="hum"):
            report(tune.audio, checks=["loudness"])

    def test_thresholds_can_be_changed(self):
        x = stereo(0.6 * np.sin(2 * np.pi * 997 * np.arange(SR) / SR))
        assert not found(report(x), "true_peak")
        assert found(report(x, limits=Limits(true_peak_dbtp=-6)), "true_peak")

    def test_silence_and_tiny_files_are_skipped_not_crashed(self):
        for n in (1, 100, SR):
            r = report(np.zeros((2, n), np.float32), {"drums": np.zeros((2, n), np.float32)}, kicks=[0.0])
            assert r.findings == [] and set(skipped(r)) == set(CHECKS)

    def test_a_broken_check_costs_only_itself(self, tune, monkeypatch):
        def broken(_):
            raise RuntimeError("no")

        monkeypatch.setitem(CHECKS, "hum", broken)
        r = report(0.5 * tune.audio)
        assert "RuntimeError" in skipped(r)["hum"] and "phase" not in skipped(r)

    def test_narrowing_by_bar_and_severity(self, tune):
        x = 0.5 * tune.audio.copy()
        x[1, 5 * SR : 9 * SR] *= -1
        r = report(x, tempo=np.linspace(118, 124, 32))
        assert {f.check for f in r.findings} == {"phase", "tempo_drift"}
        assert {f.check for f in narrow(r, min_severity="error").findings} == {"phase"}
        assert {f.check for f in narrow(r, bar_start=7).findings} == {"tempo_drift"}
        assert {f.check for f in narrow(r, checks=["phase"], bar_start=3, bar_end=3).findings} == {"phase"}

    def test_the_same_audio_gives_the_same_report(self, tune):
        x = np.clip(3 * tune.audio, -0.9, 0.9)
        assert report(x) == report(x) and len({f.id for f in report(x).findings}) == len(report(x).findings)
