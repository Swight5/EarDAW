"""Watching a project grow, whoever writes it: this program, the command line, or an agent's server."""

import json

import pytest

from stemsight.folders import Folders
from stemsight.plugins.testing import sample_analysis
from stemsight.project import save_project
from stemsight.project.follow import Follower, frame
from stemsight.service import SceneService


@pytest.fixture
def place(tmp_path):
    save_project(sample_analysis(), tmp_path / "song.stemsight")
    return tmp_path / "song.stemsight"


def grow(root, revision, changes=(), status="refining", **meta):
    with open(root / "revisions.jsonl", "a") as f:
        f.write(json.dumps({"from_revision": revision - 1, "to_revision": revision, "created_at": "2026-12-29T00:00:00Z", "refinement_status": status, "changes": list(changes)}) + "\n")
    scene = json.loads((root / "scene.json").read_text())
    scene["meta"] |= {"revision_id": revision, "refinement_status": status, **meta}
    (root / "scene.json").write_text(json.dumps(scene))


def test_nothing_new_is_no_news(place):
    f = Follower(place, 1)
    assert f.news() == [] and f.news() == []


def test_new_revisions_come_once_and_in_order(place):
    f = Follower(place, 1, rest=0)
    change = {"op": "update", "path": "/tracks/bass/events", "target_id": "ev_000000000000", "before": {"status": "draft"}, "after": {"status": "refined"}, "reason": "x"}
    grow(place, 2, [change])
    grow(place, 3)
    news = f.news()
    assert [m["type"] for m in news] == ["revision", "revision", "frame"]
    assert [m["revision_id"] for m in news[:2]] == [2, 3] and news[0]["changes"] == [change]
    assert news[2]["frame"]["meta"]["revision_id"] == 3 and f.news() == []


def test_who_comes_late_gets_what_was_missed(place):
    grow(place, 2)
    grow(place, 3)
    assert [m["revision_id"] for m in Follower(place, 2).news() if m["type"] == "revision"] == [3]


def test_a_line_that_is_still_being_written_waits(place):
    f = Follower(place, 1)
    line = json.dumps({"from_revision": 1, "to_revision": 2, "created_at": "x", "refinement_status": "draft", "changes": []}) + "\n"
    with open(place / "revisions.jsonl", "a") as out:
        out.write(line[:40])
        out.flush()
        assert f.news() == []
        out.write(line[40:])
    assert [m["revision_id"] for m in f.news() if m["type"] == "revision"] == [2]


def test_a_new_analysis_in_its_place_is_noticed(place):
    f = Follower(place, 1)
    save_project(sample_analysis(), place, overwrite=True)
    assert [m["type"] for m in f.news()] == ["replaced"] and f.news() == []


def test_a_project_that_disappears_or_breaks_is_told_once(place):
    f = Follower(place, 1, rest=0)
    (place / "scene.json").write_text("{")
    assert [m["type"] for m in f.news()] == [] and f.news() == [], "somebody may just be writing it"
    for p in (place / "revisions.jsonl", place / "scene.json"):
        p.unlink()
    assert [m["type"] for m in f.news()] == ["gone"] and f.news() == []


def test_the_frame_has_everything_but_the_events():
    scene = sample_analysis().scene
    f = frame(scene)
    assert f["beats"][:2] == [[0, 1, 1], [11025, 1, 2]] and f["meta"]["bpm"] == 120
    assert [t["name"] for t in f["tracks"]] == [t.name for t in scene.tracks] and "events" not in f["tracks"][0]
    assert f["tracks"][0]["event_count"] == len(scene.tracks[0].events) and f["residual_audit"]["null_test"]["passed"]
    json.dumps(f)


def test_the_service_follows_only_what_is_allowed(place, tmp_path):
    service = SceneService(folders=Folders.of([tmp_path]))
    assert service.follow(service.project(), 1).news() == []
