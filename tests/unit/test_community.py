"""What contributors see first: the tickets, the workflows and the guides. All of it must be true when they arrive."""

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT, MANIFEST = ROOT / "scripts" / "seed_good_first_issues.py", ROOT / "scripts" / "good_first_issues.toml"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the source archive has no tickets and workflows")


def manifest():
    return tomllib.loads(MANIFEST.read_text("utf-8"))


def tickets():
    return manifest()["issue"]


@pytest.fixture
def gh(tmp_path):
    """A stand-in for GitHub's program that writes down what it was asked, and knows one ticket already."""
    log = tmp_path / "log"
    there = json.dumps([{"title": tickets()[0]["title"]}])
    (tmp_path / "gh.py").write_text(f"import json, sys\nopen({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\nif sys.argv[1:3] == ['issue', 'list']: print({there!r})\n")
    (tmp_path / "gh").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{tmp_path}/gh.py" "$@"\n')  # a path with a space can't stand in the first line
    (tmp_path / "gh").chmod(0o755)

    def run(*args):
        log.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=os.environ | {"PATH": f"{tmp_path}:/usr/bin:/bin"})
        return r, [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return run


class TestTickets:
    def test_there_are_enough_and_none_twice(self):
        titles = [t["title"] for t in tickets()]
        assert 15 <= len(titles) == len(set(titles)) <= 20 and max(map(len, titles)) <= 80

    @pytest.mark.parametrize("ticket", tickets() if MANIFEST.exists() else [], ids=lambda t: t["title"][:40])
    def test_each_one_can_be_started_right_away(self, ticket):
        assert set(ticket) == {"title", "area", "labels", "why", "files", "new_files", "hints", "done"}
        assert "good first issue" in ticket["labels"] and set(ticket["labels"]) <= set(manifest()["labels"])
        assert len(ticket["why"]) > 60 and len(ticket["hints"]) >= 2 and len(ticket["done"]) >= 2
        assert ticket["files"] and [f for f in ticket["files"] if not (ROOT / f).exists()] == []
        assert [f for f in ticket["new_files"] if (ROOT / f).exists()] == [], "this is built already"

    def test_every_name_in_code_marks_exists(self):
        """A hint that points to something that was renamed costs a beginner an evening."""
        code = "".join(p.read_text("utf-8") for d in ("src/eardaw", "plugins", "tests", "tools", "ui/src") for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".ts", ".tsx", ".toml", ".json", ".css") and "static" not in p.parts)
        known = manifest()["new_names"]
        for t in tickets():
            for name in re.findall(r"`([A-Za-z_][\w.]*)(?:\(.*?\))?`", " ".join([t["why"], *t["hints"], *t["done"]])):
                assert name in known or all(part in code for part in name.split(".")), (t["title"], name)


class TestScript:
    def test_by_default_it_only_shows_them(self, gh):
        r, asked = gh()
        assert r.returncode == 0 and asked == [] and "nothing was sent" in r.stdout.lower()
        assert all(t["title"] in r.stdout for t in tickets())

    def test_one_ticket_in_full(self, gh):
        r, asked = gh("--show", "2")
        assert asked == [] and "- [ ] " in r.stdout and tickets()[1]["files"][0] in r.stdout

    def test_it_creates_only_what_is_missing(self, gh):
        r, asked = gh("--create", "--repo", "someone/eardaw", "--yes")
        made = [a for a in asked if a[:2] == ["issue", "create"]]
        assert r.returncode == 0, r.stderr
        assert [a[a.index("--title") + 1] for a in made] == [t["title"] for t in tickets()[1:]]
        assert all(a[a.index("--repo") + 1] == "someone/eardaw" for a in asked)
        assert {a[2] for a in asked if a[:2] == ["label", "create"]} == set(manifest()["labels"])

    @pytest.mark.parametrize("args", [["--create"], ["--create", "--repo", "GITHUB_USERNAME/eardaw", "--yes"], ["--create", "--dry-run", "--repo", "a/b"], ["--create", "--repo", "a/b"]])
    def test_it_refuses_without_a_place_or_a_clear_yes(self, gh, args):
        r, asked = gh(*args)
        assert r.returncode != 0 and asked == []

    def test_it_says_what_is_missing_without_github_s_program(self, tmp_path):
        r = subprocess.run([sys.executable, str(SCRIPT), "--create", "--repo", "a/b", "--yes"], capture_output=True, text=True, env=os.environ | {"PATH": str(tmp_path)})
        assert r.returncode == 1 and "https://cli.github.com" in r.stderr and "Traceback" not in r.stderr


class TestWorkflows:
    FILES = sorted((ROOT / ".github/workflows").glob("*.yml"))

    @pytest.mark.parametrize("file", FILES, ids=lambda p: p.name)
    def test_actions_are_pinned_and_may_only_read(self, file):
        text = file.read_text("utf-8")
        used = re.findall(r"uses: (\S+)( # v\d+\.\d+\.\d+)?", text)
        assert used and all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", u) and v for u, v in used)
        assert re.search(r"^permissions:\n  contents: read\n", text, re.M) and "pull_request_target" not in text and "secrets." not in text

    def test_ci_runs_every_test_there_is(self):
        text = (ROOT / ".github/workflows/ci.yml").read_text("utf-8")
        named = {w for files in re.findall(r"files: ([^}]+?) }", text) for w in files.split()}
        assert all((ROOT / n).exists() for n in named) and {"tests/unit", "plugins"} <= named
        missing = {str(p.relative_to(ROOT)) for p in (ROOT / "tests/integration").glob("test_*.py")} - named
        assert missing == set()

    def test_the_versions_are_those_we_promise(self):
        ci, container = ((ROOT / f).read_text("utf-8") for f in (".github/workflows/ci.yml", ".devcontainer/devcontainer.json"))
        assert set(re.findall(r'python: "(3\.\d+)"', ci)) == {"3.11", "3.12", "3.13"}
        assert "node-version: 24" in ci and '"version": "24"' in container


def test_the_studio_starts_with_the_container():
    """Not when the editor attaches: while the visitor had not trusted the folder yet, that command never ran."""
    text = (ROOT / ".devcontainer/devcontainer.json").read_text("utf-8")
    assert '"postStartCommand": "bash .devcontainer/start-studio.sh"' in text and "postAttachCommand" not in text
    subprocess.run(["bash", "-n", ROOT / ".devcontainer/start-studio.sh"], check=True)


def test_both_guides_for_agents_say_the_same():
    claude, cursor = (ROOT / "CLAUDE.md").read_text("utf-8"), (ROOT / ".cursorrules").read_text("utf-8")
    for part in ("Rules that must hold", "Commands"):
        section = re.search(rf"^## {part}\n.*?(?=^## |\Z)", claude, re.S | re.M)[0].strip()
        assert section in cursor, part
    assert [f for f in re.findall(r"`((?:src|tests|tools|ui)/[\w./]+)`", claude) if not (ROOT / f).exists()] == []


def test_claude_is_credited():
    people = json.loads((ROOT / ".all-contributorsrc").read_text("utf-8"))["contributors"]
    assert "claude" in [p["login"] for p in people]
    assert "https://github.com/claude" in (ROOT / "README.md").read_text("utf-8")


def test_launch_drafts_stay_out_of_git():
    assert ".launch-drafts/" in (ROOT / ".gitignore").read_text("utf-8").splitlines()
