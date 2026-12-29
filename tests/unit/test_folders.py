"""An agent may be tricked by anything it reads, so every path it names is hostile until it proves otherwise."""

import os
from pathlib import Path

import pytest

from stemsight.folders import Folders, NotAllowed


@pytest.fixture
def place(tmp_path):
    allowed, secret = tmp_path / "music", tmp_path / "private"
    allowed.mkdir()
    secret.mkdir()
    (allowed / "song.wav").write_bytes(b"x")
    (secret / "diary.wav").write_bytes(b"x")
    return allowed, secret


@pytest.fixture
def folders(place):
    return Folders.of([place[0]])


def project(at: Path) -> Path:
    at.mkdir(parents=True)
    (at / "scene.json").write_text('{"schema_version": "1.0.0"}')
    (at / "stems").mkdir()
    return at


class TestReading:
    def test_a_file_in_an_allowed_folder(self, folders, place):
        assert folders.existing(place[0] / "song.wav") == (place[0] / "song.wav").resolve()

    def test_a_relative_path_starts_in_the_allowed_folder_and_not_where_the_server_runs(self, folders, place, monkeypatch):
        monkeypatch.chdir(place[1])
        assert folders.existing("song.wav") == (place[0] / "song.wav").resolve()
        with pytest.raises(NotAllowed):
            folders.existing("diary.wav")

    @pytest.mark.parametrize("path", ["../private/diary.wav", "a/../../private/diary.wav", "/etc/passwd", "~/.ssh/id_rsa", "~root/x", "./../private", ".."])
    def test_paths_that_lead_outside(self, folders, path):
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.existing(path)

    @pytest.mark.parametrize("path", ["", "a\0b", "x" * 5000, "\n"])
    def test_things_that_are_no_path(self, folders, path):
        with pytest.raises(NotAllowed):
            folders.existing(path)

    def test_a_link_to_a_file_outside(self, folders, place):
        (place[0] / "link.wav").symlink_to(place[1] / "diary.wav")
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.existing("link.wav")

    def test_a_link_to_a_folder_outside(self, folders, place):
        (place[0] / "more").symlink_to(place[1])
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.existing("more/diary.wav")

    def test_a_link_that_points_to_itself(self, folders, place):
        (place[0] / "loop").symlink_to(place[0] / "loop")
        with pytest.raises(NotAllowed):
            folders.existing("loop")

    def test_a_neighbour_whose_name_starts_the_same(self, folders, place):
        other = place[0].with_name("music-private")
        other.mkdir()
        (other / "a.wav").write_bytes(b"x")
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.existing(other / "a.wav")

    def test_the_answer_does_not_tell_whether_a_file_outside_exists(self, folders, place):
        def said(name):
            with pytest.raises(NotAllowed) as e:
                folders.existing(place[1] / name)
            return str(e.value).replace(name, "?")

        assert said("diary.wav") == said("nothing.wav")

    def test_a_missing_file_inside_is_named(self, folders):
        with pytest.raises(NotAllowed, match=r"other\.wav does not exist"):
            folders.existing("other.wav")

    def test_an_allowed_folder_may_itself_be_a_link(self, place, tmp_path):
        (tmp_path / "alias").symlink_to(place[0])
        assert Folders.of([tmp_path / "alias"]).existing(tmp_path / "alias" / "song.wav").name == "song.wav"

    def test_several_folders(self, place):
        both = Folders.of(place)
        assert both.existing("song.wav").parent.name == "music"
        assert both.existing("diary.wav").parent.name == "private"


class TestWriting:
    def test_a_new_file(self, folders, place):
        assert folders.new("mix/out.wav") == place[0].resolve() / "mix" / "out.wav"

    @pytest.mark.parametrize("path", ["../out.wav", "/tmp/out.wav", "~/out.wav"])
    def test_outside(self, folders, path):
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.new(path)

    def test_the_allowed_folder_itself_is_never_a_target(self, folders, place):
        with pytest.raises(NotAllowed):
            folders.new(place[0])
        with pytest.raises(NotAllowed):
            folders.new(".")

    def test_through_a_link(self, folders, place):
        (place[0] / "out").symlink_to(place[1])
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.new("out/a.wav")

    def test_over_a_link_that_points_outside_even_when_nothing_is_there_yet(self, folders, place):
        (place[0] / "a.wav").symlink_to(place[1] / "new.wav")
        with pytest.raises(NotAllowed, match="outside the folders"):
            folders.new("a.wav")

    @pytest.mark.parametrize("inside", ["original.wav", "stems/drums.wav", "stems/new.wav", "scene.json", "midi/a.wav", "new.wav", "renders", "renders/../stems/a.wav"])
    def test_nothing_a_project_was_made_of_can_be_written(self, folders, place, inside):
        project(place[0] / "song.stemsight")
        with pytest.raises(NotAllowed, match="renders"):
            folders.new(f"song.stemsight/{inside}")

    def test_renders_go_into_the_folder_meant_for_them(self, folders, place):
        root = project(place[0] / "song.stemsight")
        assert folders.new(root / "renders" / "a.wav") == root.resolve() / "renders" / "a.wav"

    def test_renders_that_are_a_link_to_the_stems(self, folders, place):
        root = project(place[0] / "song.stemsight")
        (root / "renders").symlink_to(root / "stems")
        with pytest.raises(NotAllowed, match="renders"):
            folders.new(root / "renders" / "drums.wav")


class TestChoosingFolders:
    def test_the_whole_disk_is_refused(self):
        with pytest.raises(NotAllowed, match="whole disk"):
            Folders.of(["/"])

    def test_a_folder_that_is_not_there(self, tmp_path):
        with pytest.raises(NotAllowed, match="does not exist"):
            Folders.of([tmp_path / "nowhere"])

    def test_a_file_is_not_a_folder(self, place):
        with pytest.raises(NotAllowed, match="not a folder"):
            Folders.of([place[0] / "song.wav"])

    def test_no_folder_at_all(self):
        with pytest.raises(NotAllowed):
            Folders.of([])

    def test_a_relative_folder_is_refused_because_a_server_runs_anywhere(self):
        with pytest.raises(NotAllowed, match="full path"):
            Folders.of(["music"])

    def test_the_home_folder_can_be_written_with_a_tilde(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "Music").mkdir()
        assert Folders.of(["~/Music"]).home == (tmp_path / "Music").resolve()
        assert os.path.isabs(Folders.of(["~/Music"]).home)


def test_a_whole_project_as_a_target_only_when_asked_for(tmp_path):
    (tmp_path / "a.stemsight" / "inner").mkdir(parents=True)
    (tmp_path / "a.stemsight" / "scene.json").write_text("{}")
    f = Folders.of([tmp_path])
    with pytest.raises(NotAllowed):
        f.new("a.stemsight")
    assert f.new("a.stemsight", project_itself=True) == (tmp_path / "a.stemsight").resolve()
    for inside in ("a.stemsight/stems", "a.stemsight/inner/b.stemsight"):
        with pytest.raises(NotAllowed):
            f.new(inside, project_itself=True)
