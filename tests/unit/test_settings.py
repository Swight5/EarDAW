import pytest

from stemsight.settings import Settings, SettingsError, allow_microphone, load, settings_path


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMSIGHT_CONFIG", str(tmp_path / "deep" / "config.toml"))
    return tmp_path


def write(text):
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text(text, "utf-8")


def test_the_microphone_is_off_until_somebody_turns_it_on():
    assert load() == Settings() and load().microphone_allowed is False and load().max_minutes == 30


def test_allowing_it_once_is_remembered():
    allow_microphone()
    assert load().microphone_allowed is True


def test_allowing_it_keeps_everything_else_in_the_file():
    write('# mine\nwake_phrase = "okay studio"\n[microphone]\nallowed = false  # for now\nmax_minutes = 5\n')
    allow_microphone()
    assert load() == Settings(microphone_allowed=True, max_minutes=5, wake_phrase="okay studio")
    assert "# mine" in settings_path().read_text("utf-8")


@pytest.mark.parametrize("text", ["[microphone]\nmax_minutes = 5\n", 'wake_phrase = "hey you"\n', ""])
def test_allowing_it_works_where_the_line_is_missing(text):
    write(text)
    before = load()
    allow_microphone()
    assert load() == Settings(True, before.max_minutes, before.input, before.wake_phrase)


def test_only_the_user_can_read_the_file():
    allow_microphone()
    assert settings_path().stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("[microphone]\nallowed = 1\n", "allowed"),
        ('[microphone]\nallowed = "yes"\n', "allowed"),
        ("[microphone]\nmax_minutes = 0\n", "max_minutes"),
        ("[microphone]\nmax_minutes = true\n", "max_minutes"),
        ("[microphone]\nalowed = true\n", "alowed"),
        ("wake_phrase = 5\n", "wake_phrase"),
        ("[microphone\n", "config.toml"),
        ("microphone = true\n", "microphone"),
        ("files = 1\n", "files"),
        ('[files]\nfolders = "~/Music"\n', "folders"),
        ('[files]\nfolders = ["Music"]\n', "folders"),
        ("[files]\nfolders = [1]\n", "folders"),
        ('[files]\nfolder = ["~/Music"]\n', "folder"),
        ('[microphone]\nfolders = ["~/Music"]\n', "folders"),
    ],
)
def test_a_mistake_in_the_file_is_named_and_never_read_as_permission(text, says):
    write(text)
    with pytest.raises(SettingsError, match=says):
        load()


def test_folders_for_agents():
    assert load().folders == ()
    write('[files]\nfolders = ["~/Music", "/srv/audio"]\n')
    assert load().folders == ("~/Music", "/srv/audio")
    allow_microphone()
    assert load() == Settings(microphone_allowed=True, folders=("~/Music", "/srv/audio"))
