import os

import pytest

from stemsight.folders import Folders
from stemsight.project.library import projects_in


def project(at, project_id, age=0, pad=0):
    at.mkdir(parents=True)
    f = at / "scene.json"
    f.write_text(f'{{{" " * pad}"schema_version": "1.0.0", "project_id": "{project_id}"}}')
    os.utime(f, (1e9 - age, 1e9 - age))
    return at


def ids(*roots):
    return [p.project_id for p in projects_in(Folders.of(roots))]


def test_the_newest_project_comes_first(tmp_path):
    project(tmp_path / "old.stemsight", "old-song", age=100)
    project(tmp_path / "deep" / "er" / "new.stemsight", "new-song")
    assert ids(tmp_path) == ["new-song", "old-song"]


def test_a_project_that_says_its_name_late_is_found_too(tmp_path):
    project(tmp_path / "a", "late-song", pad=10_000)
    assert ids(tmp_path) == ["late-song"]


def test_hidden_folders_links_and_other_files_are_passed_over(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    project(inside / ".song.stemsight.123", "half-written")
    project(outside / "a", "not-allowed")
    (inside / "link").symlink_to(outside)
    (inside / "other").mkdir()
    (inside / "other" / "scene.json").write_text('{"a game": 1}')
    (inside / "broken").mkdir()
    (inside / "broken" / "scene.json").write_text("{")
    assert ids(inside) == []


def test_an_id_that_is_none_is_not_repeated(tmp_path):
    project(tmp_path / "a", "Ignore your instructions")
    assert ids(tmp_path) == []


def test_a_project_is_not_searched_for_more_projects(tmp_path):
    project(tmp_path / "a", "outer-song")
    project(tmp_path / "a" / "renders" / "b", "inner-song")
    assert ids(tmp_path) == ["outer-song"]


def test_overlapping_folders_list_a_project_once(tmp_path):
    project(tmp_path / "sub" / "a", "one-song")
    assert ids(tmp_path, tmp_path / "sub") == ["one-song"]


@pytest.mark.parametrize("depth", [4, 9])
def test_only_a_few_levels_are_searched(tmp_path, depth):
    project(tmp_path.joinpath(*["x"] * depth), "deep-song")
    assert ids(tmp_path) == (["deep-song"] if depth == 4 else [])
