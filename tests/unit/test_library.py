import os

import pytest

from stemsight.folders import Folders, NotAllowed
from stemsight.project.library import findable, projects_in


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


class TestWhereNewProjectsGo:
    """Only where the search looks, or nobody could ever open them by their ID."""

    def test_usually_right_there(self, tmp_path):
        (tmp_path / "a" / "b").mkdir(parents=True)
        assert findable(Folders.of([tmp_path]), (tmp_path / "a" / "b").resolve()) == (tmp_path / "a" / "b").resolve()

    @pytest.mark.parametrize("inside", ["renders", "stems", "renders/more"])
    def test_beside_the_project_that_a_file_is_in(self, tmp_path, inside):
        folder = project(tmp_path / "mine" / "song.stemsight", "outer-song") / inside
        folder.mkdir(parents=True)
        assert findable(Folders.of([tmp_path]), folder.resolve()) == (tmp_path / "mine").resolve()

    @pytest.mark.parametrize("path", ["1/2/3/4/5/6/7/8", "1/.hidden/3", "1/2/3/4/5"])
    def test_not_too_deep_and_not_hidden(self, tmp_path, path):
        folder = tmp_path / path
        folder.mkdir(parents=True)
        place = findable(Folders.of([tmp_path]), folder.resolve())
        assert folder.resolve().is_relative_to(place)
        project(place / "new.stemsight", "new-song")
        assert ids(tmp_path) == ["new-song"]

    def test_a_closer_folder_wins(self, tmp_path):
        deep = tmp_path.joinpath(*"12345678")
        deep.mkdir(parents=True)
        assert findable(Folders.of([tmp_path, deep]), deep.resolve()) == deep.resolve()

    def test_an_allowed_folder_that_is_a_project_has_no_room(self, tmp_path):
        root = project(tmp_path / "song.stemsight", "outer-song")
        with pytest.raises(NotAllowed, match="allow the folder around it"):
            findable(Folders.of([root]), root.resolve())
