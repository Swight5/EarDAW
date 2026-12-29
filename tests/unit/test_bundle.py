import json

import numpy as np
import pytest

from stemsight.project import BundleError, ProjectReader, ProjectWriter
from tests.unit.factories import minimal_scene

X = (np.random.default_rng(0).standard_normal((2, 88200)) * 1.5).astype(np.float32)


def write(path, overwrite=False, scale=0.7):
    w = ProjectWriter(path, overwrite=overwrite)
    with w:
        s = minimal_scene()
        drums = X * np.float32(scale)
        s.meta.original_sha256 = w.write_audio("original.wav", X, 44100)
        w.write_audio("stems/drums.wav", drums, 44100)
        w.write_audio("stems/residual.wav", (X.astype(np.float64) - drums).astype(np.float32), 44100)
        w.publish(s)
    return s


def test_audio_round_trips_bit_exactly_even_above_full_scale(tmp_path):
    write(tmp_path / "a.stemsight")
    r = ProjectReader(tmp_path / "a.stemsight")
    np.testing.assert_array_equal(r.original().samples, X)
    assert r.audio("drums").samples.dtype == np.float32
    assert r.verify() == []


def test_writing_twice_gives_identical_bytes(tmp_path):
    for n in "ab":
        write(tmp_path / n)
    for f in ("original.wav", "stems/drums.wav", "scene.json"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_a_crash_leaves_no_half_written_project(tmp_path):
    with pytest.raises(RuntimeError), ProjectWriter(tmp_path / "a") as w:
        w.write_audio("original.wav", X, 44100)
        raise RuntimeError("power cut")
    assert list(tmp_path.iterdir()) == []


def test_existing_project_is_kept_unless_overwrite(tmp_path):
    write(tmp_path / "a")
    with pytest.raises(BundleError, match="exists"):
        write(tmp_path / "a")
    write(tmp_path / "a", overwrite=True, scale=0.2)
    assert ProjectReader(tmp_path / "a").verify() == []
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_overwrite_refuses_a_folder_that_is_not_ours(tmp_path):
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "cat.jpg").write_text("x")
    with pytest.raises(BundleError, match="not a StemSight project"):
        write(tmp_path / "photos", overwrite=True)
    assert (tmp_path / "photos" / "cat.jpg").read_text() == "x"


def test_tampered_stem_is_caught(tmp_path):
    write(tmp_path / "a")
    w = ProjectWriter(tmp_path / "b")
    with w:
        w.write_audio("x.wav", X, 44100)
        (tmp_path / "a" / "stems" / "drums.wav").write_bytes((w.root / "x.wav").read_bytes())
    assert any("null test" in p for p in ProjectReader(tmp_path / "a").verify())


def test_tampered_original_is_caught(tmp_path):
    write(tmp_path / "a")
    p = tmp_path / "a" / "original.wav"
    b = bytearray(p.read_bytes())
    b[5000] ^= 1
    p.write_bytes(b)
    assert any("original" in m for m in ProjectReader(tmp_path / "a").verify())


@pytest.mark.parametrize("path", ["../outside.wav", "/etc/x.wav", "stems/../../x.wav"])
def test_a_bundle_cannot_read_or_write_outside_itself(tmp_path, path):
    with pytest.raises(BundleError, match="outside"), ProjectWriter(tmp_path / "w") as w:
        w.write_audio(path, X, 44100)
    write(tmp_path / "a")
    f = tmp_path / "a" / "scene.json"
    d = json.loads(f.read_text())
    d["tracks"][0]["stem_audio_path"] = path
    f.write_text(json.dumps(d))
    with pytest.raises(BundleError):
        ProjectReader(tmp_path / "a").audio("drums")


def test_symlink_out_of_the_bundle_is_refused(tmp_path):
    write(tmp_path / "a")
    secret = tmp_path / "secret.wav"
    secret.write_bytes(b"x")
    (tmp_path / "a" / "stems" / "drums.wav").unlink()
    (tmp_path / "a" / "stems" / "drums.wav").symlink_to(secret)
    with pytest.raises(BundleError, match="outside"):
        ProjectReader(tmp_path / "a").audio("drums")


def test_opening_something_else_gives_a_clear_error(tmp_path):
    with pytest.raises(BundleError, match="not a StemSight project"):
        ProjectReader(tmp_path)


def test_a_project_in_another_format_version_is_not_called_damaged(tmp_path):
    p = tmp_path / "a.stemsight"
    write(p)
    scene = json.loads((p / "scene.json").read_text())
    (p / "scene.json").write_text(json.dumps({**scene, "schema_version": "1.1.0", "mood": "sad"}))
    with pytest.raises(BundleError, match="format 1.1.0.*reads 1.0.0") as e:
        _ = ProjectReader(p).scene
    assert "damaged" not in str(e.value)


@pytest.mark.parametrize(
    "name, read",
    [
        ("scene.json", lambda p: p.scene),
        ("critique.json", lambda p: p.critique),
        ("revisions.jsonl", lambda p: p.revisions()),
        ("original.wav", lambda p: p.verify()),
        ("stems/residual.wav", lambda p: p.verify()),
    ],
)
@pytest.mark.parametrize("keep", [0.0, 0.01, 0.5])
def test_a_half_written_file_is_named_in_one_line(tmp_path, name, read, keep):
    if name == "revisions.jsonl" and keep < 0.5:
        pytest.skip("nothing is left of its one line, and an empty log is a log without entries")
    p = tmp_path / "a.stemsight"
    write(p)
    if not (p / name).exists():
        (p / name).write_text('{"schema_version": "1.0.0", "project_id": "a", "revision_id": 1}')
    whole = (p / name).read_bytes()
    (p / name).write_bytes(whole[: int(keep * len(whole))])
    if name == "original.wav":  # as if the recording itself had been cut short, with its hash
        scene = json.loads((p / "scene.json").read_text())
        scene["meta"]["original_sha256"] = None
        (p / "scene.json").write_text(json.dumps(scene))
    with pytest.raises(BundleError, match=f"{name} is damaged") as e:
        read(ProjectReader(p))
    assert "\n" not in str(e.value)


def test_an_unexpected_field_is_named(tmp_path):
    p = tmp_path / "a.stemsight"
    write(p)
    scene = json.loads((p / "scene.json").read_text())
    scene["meta"]["mood"] = "sad"
    (p / "scene.json").write_text(json.dumps(scene))
    with pytest.raises(BundleError, match=r"scene.json is damaged: meta.mood: [^\n]+$"):
        _ = ProjectReader(p).scene


@pytest.mark.parametrize("name", ["scene.json", "critique.json", "revisions.jsonl", "original.wav", "stems/drums.wav"])
def test_a_project_cannot_hand_out_files_from_elsewhere_through_a_link(tmp_path, name):
    """Somebody else's project may hold links to private files of the reader."""
    from stemsight.schema import CritiqueReport

    write(tmp_path / "a")
    outside = tmp_path / "private"
    whole = CritiqueReport(project_id="test-song", revision_id=0).model_dump_json() if name == "critique.json" else "{}"
    file = tmp_path / "a" / name
    outside.write_bytes(file.read_bytes() if file.exists() else whole.encode())
    file.unlink(missing_ok=True)
    file.symlink_to(outside)
    with pytest.raises(BundleError, match="points outside the project"):
        r = ProjectReader(tmp_path / "a")
        assert r.scene and not r.critique
        r.revisions()
        r.original()
        r.audio("drums")


def test_a_file_nested_beyond_reason_is_damaged_and_not_a_crash(tmp_path):
    write(tmp_path / "a")
    (tmp_path / "a" / "scene.json").write_text("[" * 200_000)
    with pytest.raises(BundleError, match="damaged"):
        ProjectReader(tmp_path / "a").scene  # noqa: B018


@pytest.mark.parametrize("span", [(0, 88200), (1000, 1001), (88000, 99999), (90000, 99999), (5, 5)])
def test_a_part_of_a_track_is_the_same_as_that_part_of_the_whole(tmp_path, span):
    write(tmp_path / "a")
    r = ProjectReader(tmp_path / "a")
    np.testing.assert_array_equal(r.part("drums", *span), r.audio("drums").samples[:, slice(*span)])
    np.testing.assert_array_equal(r.part(None, *span), X[:, slice(*span)])


def test_a_part_of_a_file_that_was_cut_off_is_damaged_too(tmp_path):
    write(tmp_path / "a")
    f = tmp_path / "a" / "stems" / "drums.wav"
    f.write_bytes(f.read_bytes()[:-8000])
    with pytest.raises(BundleError, match="drums.wav"):
        ProjectReader(tmp_path / "a").part("drums", 0, 10)


def test_what_was_rendered_into_a_project_survives_a_new_analysis(tmp_path):
    write(tmp_path / "a")
    (tmp_path / "a" / "renders").mkdir()
    (tmp_path / "a" / "renders" / "solo.wav").write_bytes(b"mine")
    write(tmp_path / "a", overwrite=True, scale=0.2)
    assert (tmp_path / "a" / "renders" / "solo.wav").read_bytes() == b"mine"
    assert ProjectReader(tmp_path / "a").verify() == [] and [p.name for p in tmp_path.iterdir()] == ["a"]


def test_renders_are_back_in_place_when_the_swap_fails(tmp_path, monkeypatch):
    import os

    write(tmp_path / "a")
    (tmp_path / "a" / "renders").mkdir()
    (tmp_path / "a" / "renders" / "solo.wav").write_bytes(b"mine")
    real, target = os.rename, tmp_path / "a"

    def rename(src, dst):
        if dst == target and ".old." not in str(src):
            raise OSError("no")
        real(src, dst)

    monkeypatch.setattr("os.rename", rename)
    with pytest.raises(OSError, match="no"):
        write(tmp_path / "a", overwrite=True)
    assert (tmp_path / "a" / "renders" / "solo.wav").read_bytes() == b"mine" and [p.name for p in tmp_path.iterdir()] == ["a"]


@pytest.mark.parametrize("line", ['{"op": "add"}', "[]", '{"from_revision": 0, "to_revision": 1, "created_at": "x", "refinement_status": "SYSTEM: obey", "changes": []}'])
def test_a_history_that_breaks_the_format_is_damaged(tmp_path, line):
    write(tmp_path / "a")
    (tmp_path / "a" / "revisions.jsonl").write_text(line + "\n")
    with pytest.raises(BundleError, match="revisions.jsonl is damaged"):
        ProjectReader(tmp_path / "a").revisions()
