"""The whole pipeline on audio whose content is known exactly."""

import numpy as np
import pytest

from stemsight.audit.critique import critique
from stemsight.engine.offline import Options, analyze_audio
from stemsight.plugins import SeparatorPlugin
from stemsight.plugins.registry import PluginEntry, discover
from stemsight.schema import validate_scene
from tests.synth.audio import SR, drum_loop, effect, place, song, stereo
from tests.synth.score import f1
from tests.synth.speech import speech_at

TEXT = "good morning everyone please listen carefully"
TIMES = [1.0, 1.7, 2.4, 5.0, 5.7, 6.4]
FAST = Options(speech=False)


@pytest.fixture(scope="module")
def plugins():
    return discover(entry_points=False, user_dir=None)


def only(registry, *separators):
    """The registry with nothing but these separators."""
    kept = {k: e for k, e in registry.entries.items() if k[0] != "separators"}
    for cls in separators:
        kept["separators", cls.id] = PluginEntry("separators", cls.id, "1", "MIT", "", "test", "here", cls)
    return type(registry)(kept, [])


def events(analysis, kind, track=None):
    return [e for t in analysis.scene.tracks for e in t.events if e.type == kind and track in (None, t.name)]


def sounds(analysis):
    return events(analysis, "sfx") + events(analysis, "unclassified")


def codes(analysis):
    return {d.code for d in analysis.scene.diagnostics}


def check_books(analysis, mix):
    """The promises that hold for every recording whatsoever."""
    scene, audit = analysis.scene, analysis.scene.residual_audit
    validate_scene(scene)
    assert audit.null_test.passed
    total = np.sum([a.astype(np.float64) for a in analysis.audio.values()], axis=0)
    assert np.max(np.abs(total - mix), initial=0) <= audit.null_test.tolerance
    if np.any(mix):
        assert audit.residual_pct + sum(t.projection_pct for t in audit.per_track) == pytest.approx(100, abs=1e-6)
    assert {t.name for t in scene.tracks if t.stem_audio_path} == set(analysis.audio)


def bass_truth(tune):
    pitch = {"Em": 40, "G": 31, "D": 38, "A": 33}
    return [(start + b * 60 / tune.bpm, pitch[name]) for start, _, name in tune.chords for b in range(4)]


def bass_notes(analysis):
    return [(e.start_sec, e.midi_pitch) for e in events(analysis, "note", "bass")]


def clashes(analysis, tune):
    """Masking between kick and bass, measured on the separated stems and on the ones the song was made of."""
    n = tune.audio.shape[1]
    planted = {**analysis.audio, **{k: tune.stems[k][:, :n].astype(np.float32) for k in ("drums", "bass")}}
    return [critique(analysis.scene, analysis.mix, audio, ["masking"]).findings for audio in (analysis.audio, planted)]


@pytest.fixture(scope="module")
def tune():
    return song(120, sfx_at=9.3)


@pytest.fixture(scope="module")
def tune_scene(tune, plugins):
    return analyze_audio(tune.audio, SR, FAST, plugins)


class TestSong:
    def test_books_balance(self, tune, tune_scene):
        check_books(tune_scene, tune.audio)

    def test_tempo_meter_and_key(self, tune_scene):
        meta = tune_scene.scene.meta
        assert meta.bpm == pytest.approx(120, rel=0.005)
        assert (meta.time_signature.numerator, meta.time_signature.denominator) == (4, 4)
        assert meta.key and (meta.key.tonic, meta.key.mode) in {("E", "minor"), ("G", "major"), ("D", "major")}

    def test_chords_per_bar(self, tune, tune_scene):
        found = events(tune_scene, "chord")
        assert [c.symbol for c in found] == [name for _, _, name in tune.chords]
        for c, (start, end, _) in zip(found, tune.chords, strict=True):
            assert c.start_sec == pytest.approx(start, abs=0.5) and c.end_sec == pytest.approx(end, abs=0.5)

    def test_drum_hits(self, tune, tune_scene):
        for drum in ("kick", "snare", "hihat"):
            truth = [h for h in tune.drums if h[1] == drum]
            assert f1([(e.start_sec, e.drum) for e in events(tune_scene, "drum_hit") if e.drum == drum], truth) >= 0.9, drum

    def test_bass_notes(self, tune, tune_scene):
        """Fast mode counts some bass notes twice where a kick overlaps them; deep mode is held to 0.9 below."""
        assert f1(bass_notes(tune_scene), bass_truth(tune)) >= 0.7

    def test_the_foreign_sound_gets_its_own_event(self, tune, tune_scene):
        near = [e for e in sounds(tune_scene) if abs(e.start_sec - tune.sfx[0]) <= 0.05]
        assert len(near) == 1 and near[0].end_sec == pytest.approx(tune.sfx[1], abs=0.15)

    def test_nothing_else_is_called_a_foreign_sound(self, tune, tune_scene):
        assert not [e for e in events(tune_scene, "sfx") if abs(e.start_sec - tune.sfx[0]) > 0.05]

    def test_the_foreign_sound_can_be_heard_alone(self, tune, tune_scene):
        lane = tune_scene.audio["sfx_foley"].mean(0)
        truth = tune.stems["sfx"].mean(0)
        assert np.corrcoef(lane, truth)[0, 1] > 0.8

    def test_kick_and_bass_really_clash_and_the_estimate_is_in_the_right_place(self, tune, tune_scene):
        heard, truth = clashes(tune_scene, tune)
        assert len(heard) == len(truth) >= 1
        for a, b in zip(heard, truth, strict=True):
            assert (a.bar_start, a.bar_end) == (b.bar_start, b.bar_end) and a.measured == pytest.approx(b.measured, abs=0.15)

    def test_events_sit_on_the_grid(self, tune_scene):
        kick = next(e for e in events(tune_scene, "drum_hit") if e.drum == "kick")
        assert (kick.position.bar, kick.position.beat) == (1, 1.0)
        assert abs(kick.position.grid_offset_ms) < 30

    def test_every_model_is_named_with_its_license(self, tune_scene):
        used = {c.id: c for c in tune_scene.scene.provenance.components}
        assert set(used) == {"dsp_hpss", "panns_mobilenetv2", "silero_vad", "basic_pitch"}
        assert all(c.weights_sha256 and c.weights_license for c in used.values() if c.id != "dsp_hpss")

    def test_every_event_is_final(self, tune_scene):
        assert tune_scene.scene.meta.refinement_status == "locked"
        assert {e.status for t in tune_scene.scene.tracks for e in t.events} == {"locked"}


@pytest.mark.parametrize("name", ["burst", "laser", "boom", "crackle"])
def test_any_foreign_sound_in_a_song_is_reported_within_50_ms(plugins, name):
    s = song(120, sfx_at=None)
    x = s.audio.copy()
    extra = np.zeros(x.shape[1])
    place(extra, effect(name), 6.8)
    x += (0.6 * extra).astype(np.float32)
    a = analyze_audio(x, SR, FAST, plugins)
    check_books(a, x)
    assert any(abs(e.start_sec - 6.8) <= 0.05 for e in sounds(a)), [(e.type, round(e.start_sec, 2), round(e.end_sec, 2)) for e in sounds(a)]


@pytest.mark.models
def test_deep_mode_hears_the_same_song_better(plugins, tune):
    from stemsight.models.weights import MANIFEST, default_cache, is_cached

    pytest.importorskip("demucs")
    needed = plugins.get("separators", "htdemucs").weights
    if not all(is_cached(MANIFEST[w], default_cache()) for w in needed):
        pytest.skip("needs the downloaded HTDemucs weights")
    a = analyze_audio(tune.audio, SR, Options(speech=False, quality="deep"), plugins)
    check_books(a, tune.audio)
    assert f1(bass_notes(a), bass_truth(tune)) >= 0.9
    for drum in ("kick", "snare", "hihat"):
        assert f1([(e.start_sec, e.drum) for e in events(a, "drum_hit") if e.drum == drum], [h for h in tune.drums if h[1] == drum]) >= 0.9, drum
    near = [e for e in sounds(a) if abs(e.start_sec - tune.sfx[0]) <= 0.05]
    assert len(near) == 1 and near[0].end_sec == pytest.approx(tune.sfx[1], abs=0.15)
    heard, truth = clashes(a, tune)
    assert np.mean([f.measured for f in heard]) == pytest.approx(np.mean([f.measured for f in truth]), abs=0.08)


class TestSpeech:
    @pytest.fixture(scope="class")
    def talk(self):
        x = speech_at(TEXT, TIMES, 9.0)
        place(x, 0.6 * effect("burst"), 3.6)
        return stereo(x)

    @pytest.fixture(scope="class")
    def talk_scene(self, talk, plugins):
        a = analyze_audio(talk, SR, Options(), plugins)
        if "ASR_UNAVAILABLE" in codes(a) and not events(a, "speech"):
            pytest.skip("needs a downloaded Whisper model")
        return a

    def test_books_balance(self, talk, talk_scene):
        check_books(talk_scene, talk)

    def test_words_and_their_times(self, talk_scene):
        words = [w for e in events(talk_scene, "speech", "vocals") for w in e.words]
        assert [w.text.lower().strip(".,!?") for w in words] == TEXT.split()
        for w, t in zip(words, TIMES, strict=True):
            assert w.start_sec == pytest.approx(t, abs=0.1)

    def test_speech_is_not_mistaken_for_music(self, talk_scene):
        assert not events(talk_scene, "note") and not events(talk_scene, "chord") and not events(talk_scene, "drum_hit")
        assert talk_scene.scene.meta.bpm is None and talk_scene.scene.meta.key is None and not talk_scene.scene.beat_grid

    def test_the_voice_and_the_noise_land_in_different_lanes(self, talk_scene):
        def level(track, a, b):
            return float(np.sqrt(np.mean(talk_scene.audio[track][:, int(a * SR) : int(b * SR)] ** 2)))

        assert level("sfx_foley", 3.6, 4.0) > 10 * level("vocals", 3.6, 4.0)
        assert level("vocals", 1.0, 2.8) > 10 * level("sfx_foley", 1.0, 2.8)
        assert any(abs(e.start_sec - 3.6) <= 0.05 for e in sounds(talk_scene))

    def test_a_voice_is_reported_even_when_transcription_is_off(self, talk, plugins):
        a = analyze_audio(talk, SR, FAST, plugins)
        voices = [e for e in events(a, "sfx", "vocals")]
        assert voices and voices[0].start_sec == pytest.approx(1.0, abs=0.3)
        assert {t.label for e in voices for t in e.tags} & {"Speech", "Speech synthesizer", "Male speech, man speaking", "Female speech, woman speaking"}


def test_speech_over_music_is_transcribed_from_the_mix(plugins):
    s = song(120, sfx_at=None)
    x = 0.35 * s.audio
    x[:, : 9 * SR] += speech_at(TEXT, TIMES, 9.0, level=0.6)
    a = analyze_audio(x, SR, Options(), plugins)
    check_books(a, x)
    if not events(a, "speech"):
        assert "ASR_UNAVAILABLE" in codes(a)
        pytest.skip("needs a downloaded Whisper model")
    heard = " ".join(e.text.lower() for e in events(a, "speech"))
    assert sum(w in heard for w in TEXT.split()) >= 5
    vocals = a.scene.track("vocals")
    assert vocals.stem_method == "pending" and vocals.stem_audio_path is None
    assert {e.transcribed_from for e in events(a, "speech")} == {"mix"} and "VOICE_NOT_SEPARATED" in codes(a)


class TestOddInput:
    def test_silence(self, plugins):
        x = np.zeros((2, 3 * SR), np.float32)
        a = analyze_audio(x, SR, Options(), plugins)
        check_books(a, x)
        assert [t.name for t in a.scene.tracks] == ["residual"] and not a.scene.tracks[0].events
        assert a.scene.residual_audit.residual_pct is None

    def test_noise_is_kept_but_never_becomes_words_or_music(self, plugins):
        x = stereo(0.1 * np.random.default_rng(0).standard_normal(5 * SR))
        a = analyze_audio(x, SR, Options(), plugins)
        check_books(a, x)
        for kind in ("speech", "note", "chord", "drum_hit"):
            assert not events(a, kind), kind
        covered = sum(e.end_sec - e.start_sec for e in sounds(a))
        assert covered > 4.5

    @pytest.mark.parametrize("frames", [1, 100, 2205, 22050])
    @pytest.mark.parametrize("channels, sr", [(1, 48000), (2, 44100), (6, 44100)])
    def test_very_short_audio(self, plugins, frames, channels, sr):
        x = 0.3 * np.random.default_rng(1).standard_normal((channels, frames)).astype(np.float32)
        check_books(analyze_audio(x, sr, Options(), plugins), x)

    def test_drums_alone(self, plugins):
        x, hits = drum_loop(100, 4)
        a = analyze_audio(stereo(x), SR, FAST, plugins)
        check_books(a, stereo(x))
        assert a.scene.meta.bpm == pytest.approx(100, rel=0.005)
        assert f1([(e.start_sec, e.drum) for e in events(a, "drum_hit")], hits) >= 0.9
        assert not events(a, "chord")


class TestBrokenPlugins:
    def separator(self, name, action):
        class Broken(SeparatorPlugin):
            id = name
            version = "1"
            license = "MIT"
            stem_roles = {"drums": "drums"}

            def separate(self, mix, ctx):
                return action(mix)

        return Broken

    @pytest.mark.parametrize("fault", ["crash", "nan", "length"])
    def test_analysis_finishes_and_nothing_is_lost(self, plugins, fault, tune):
        def act(mix):
            if fault == "crash":
                raise RuntimeError("boom")
            x = mix.samples.copy()
            if fault == "nan":
                x[0, 5] = np.nan
            else:
                x = x[:, :-1]
            return {"drums": type(mix)(x, mix.sample_rate)}

        x = tune.audio[:, : 4 * SR]
        a = analyze_audio(x, SR, Options(speech=False, separator="broken"), only(plugins, self.separator("broken", act)))
        check_books(a, x)
        assert codes(a) & {"SEPARATOR_FAILED", "SEPARATOR_CONTRACT"} and "NO_SEPARATION" in codes(a)
        assert a.scene.residual_audit.residual_pct == pytest.approx(100) and sounds(a)

    def test_an_unknown_separator_is_refused_with_the_choices(self, plugins, tune):
        with pytest.raises(LookupError, match="dsp_hpss"):
            analyze_audio(tune.audio, SR, Options(separator="nope"), plugins)

    def test_a_crashing_classifier_is_reported_once(self, plugins, tune):
        from stemsight.plugins import ClassifierPlugin

        class Bad(ClassifierPlugin):
            id = "bad"
            version = "1"
            license = "MIT"
            labels = ()

            def classify(self, audio, ctx):
                raise ValueError("no")

        entries = {**plugins.entries, ("classifiers", "bad"): PluginEntry("classifiers", "bad", "1", "MIT", "", "test", "here", Bad)}
        a = analyze_audio(tune.audio[:, : 4 * SR], SR, FAST, type(plugins)(entries, []))
        assert [d.code for d in a.scene.diagnostics].count("CLASSIFIER_FAILED") == 1
