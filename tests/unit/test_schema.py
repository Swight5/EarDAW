import copy
import json
from importlib import resources

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from stemsight.schema import (
    ChordEvent,
    DrumEvent,
    NoteEvent,
    Scene,
    SceneInvalid,
    SfxEvent,
    SpeechEvent,
    Tag,
    Track,
    UnclassifiedEvent,
    event_id,
    validate_scene,
)
from tests.unit.factories import minimal_scene

BASE = dict(start_sample=0, end_sample=44100, start_sec=0.0, end_sec=1.0, confidence=0.9, source="t")


def ev(cls, n=0, **k):
    return cls(id=event_id("t", n), **{**BASE, **k})


def test_every_event_type_satisfies_the_approved_contract():
    s = minimal_scene()
    s.tracks[0].events = [
        ev(NoteEvent, 1, midi_pitch=60, velocity=90),
        ev(ChordEvent, 2, symbol="Em", root="E", quality="min", bass="E"),
        ev(DrumEvent, 3, drum="kick", velocity=100),
        ev(SfxEvent, 4, tags=[Tag(label="Door", confidence=0.5, source="t")], level_dbfs=-20),
        ev(SpeechEvent, 5, text="hi", transcribed_from="vocals_stem"),
        ev(UnclassifiedEvent, 6, reason="significant_residual", level_dbfs=-30, spectral_centroid_hz=1000),
    ]
    validate_scene(s)


def test_scene_survives_a_json_round_trip():
    s = minimal_scene()
    assert Scene.model_validate_json(s.model_dump_json()) == s


def test_event_ids_are_deterministic_and_distinct():
    assert event_id("a", 1) == event_id("a", 1) != event_id("a", 2)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda s: s.tracks.append(copy.deepcopy(s.tracks[-1])), "residual"),
        (lambda s: s.tracks.insert(0, Track(name="drums", role="drums")), "track names"),
        (lambda s: setattr(s.tracks[0], "stem_audio_path", "../../etc/passwd"), "bundle"),
        (lambda s: setattr(s.tracks[0], "stem_audio_path", "/etc/passwd"), "bundle"),
        (lambda s: s.tracks[0].events.append(ev(DrumEvent, drum="kick", velocity=1, start_sample=9, end_sample=3)), "ends before"),
        (lambda s: s.tracks[0].events.append(ev(DrumEvent, drum="kick", velocity=1, end_sec=5.0)), "seconds"),
        (lambda s: s.tracks[0].events.extend([ev(DrumEvent, drum="kick", velocity=1)] * 2), "event ids"),
        (lambda s: setattr(s.residual_audit, "residual_pct", 7.0), "100%"),
    ],
)
def test_semantic_rules_json_schema_cannot_express(mutate, message):
    s = minimal_scene()
    mutate(s)
    with pytest.raises(SceneInvalid, match=message):
        validate_scene(s)


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Track(name="x", role="drums", surprise=1)


@pytest.mark.parametrize("name", ["scene", "critique", "revision"])
def test_every_schema_has_a_permanent_name_that_needs_no_domain(name):
    schema = json.loads(resources.files("stemsight.schema").joinpath(f"{name}.schema.json").read_text("utf-8"))
    assert schema["$id"] == f"urn:stemsight:schema:{name}:{Scene.model_fields['schema_version'].default}"
    Draft202012Validator.check_schema(schema)
