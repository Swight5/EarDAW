"""What gets published must not say who made it, or on which computer."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]
HOME = re.compile(rb"(?:/Users|/home|\\Users)[/\\]+[A-Za-z0-9_.-]+")

FOLDERS = ("src", "plugins", "docs", "tests", "tools", "ui/src", "ui/tests", "ui/public")
NOT_PACKED = (".github", ".devcontainer", "scripts")


def test_the_source_archive_takes_only_listed_files():
    """Caches of test tools name the home folder, and the build tool does not see that git ignores them."""
    build = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]
    listed = build.get("sdist", {}).get("only-include", [])
    assert {name for name in listed if not (ROOT / name).is_file()} == set(FOLDERS)


def test_no_file_names_a_home_folder():
    """Tools leave such paths behind. PyTorch, for one, writes the source file of every step into the models it exports."""
    files = [p for p in ROOT.iterdir() if p.is_file()]
    for folder in (*FOLDERS, *NOT_PACKED):
        files += [p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert len(files) > 100
    found = {str(p.relative_to(ROOT)): sorted(set(HOME.findall(p.read_bytes())))[:3] for p in files}
    assert not {name: paths for name, paths in found.items() if paths}


def test_the_package_check_finds_what_must_not_be_published(tmp_path, monkeypatch):
    """A check that never fails proves nothing, so this gives it an archive with one of each."""
    import importlib.util
    import zipfile

    spec = importlib.util.spec_from_file_location("check_package", ROOT / "tools" / "check_package.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool.getpass, "getuser", lambda: "janedoe")
    bad = {"a.js": f"// {Path.home()}/x", "b.bin": "\0JANEDOE\0", "ui/node_modules/x.js": "", "ui/app.js.map": "", "c.txt": "/Users" + "/somebody/song"}
    good = {"d.py": "x = 1", "e.md": "~/Music"}
    with zipfile.ZipFile(tmp_path / "x.whl", "w") as z:
        for name, text in (bad | good).items():
            z.writestr(name, text)
    found = " ".join(tool.problems(tmp_path / "x.whl"))
    assert all(name in found for name in bad) and not any(name in found for name in good)
    monkeypatch.setattr(tool.getpass, "getuser", lambda: "runner")
    assert "the account name" not in tool.private_words() and "the home folder" in tool.private_words()
