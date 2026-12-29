"""The page in the package is built from ui/ and committed, so that nobody needs Node. These tests keep the two together."""

import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
UI, PAGE = ROOT / "ui", ROOT / "src" / "stemsight" / "studio" / "static"
FREE = {"MIT", "ISC", "0BSD", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "OFL-1.1"}


def shipped():
    lock = json.loads((UI / "package-lock.json").read_text("utf-8"))["packages"]
    return {name.removeprefix("node_modules/"): p for name, p in lock.items() if name and not p.get("dev")}


def test_the_page_was_built_from_these_sources():
    """If this fails, run `npm ci --ignore-scripts && npm run build` in ui/ and commit what it writes."""
    files = [UI / "index.html", UI / "package-lock.json", UI / "vite.config.ts"]
    files += [p for folder in ("src", "public") for p in (UI / folder).rglob("*") if p.is_file() and not p.name.startswith(".")]
    said = hashlib.sha256()
    for name, p in sorted((p.relative_to(UI).as_posix(), p) for p in files):
        text = p.read_bytes().replace(b"\r\n", b"\n")
        said.update(f"{name}\n{hashlib.sha256(text).hexdigest()}\n".encode())
    assert (PAGE / "sources.sha256").read_text("utf-8").strip() == said.hexdigest()


def test_the_page_asks_for_nothing_outside_this_computer():
    html = (PAGE / "index.html").read_text("utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)|<style|\bstyle=|\bon\w+=", html)
    for link in re.findall(r'(?:src|href)="([^"]+)"', html):
        assert link.startswith("/") and (PAGE / link[1:]).is_file(), link
    for css in PAGE.rglob("*.css"):
        links = re.findall(r"url\(([^)]+)\)", css.read_text("utf-8"))
        assert links and all((PAGE / link.strip("\"'").lstrip("/")).is_file() for link in links), links
    assert not [p.name for p in PAGE.rglob("*") if p.suffix in (".map", ".ts", ".tsx")]


def test_the_licenses_of_everything_in_the_page_come_with_it():
    text, listed = (PAGE / "licenses.txt").read_text("utf-8"), (ROOT / "THIRD_PARTY_LICENSES.md").read_text("utf-8")
    assert len(shipped()) == 6
    for name, p in shipped().items():
        assert f"{name} {p['version']}" in text and f"`{name}`" in listed, name
    words = " ".join(text.split())
    assert words.count("free of charge, to any person obtaining a copy of this software") == 3 and words.count("SIL OPEN FONT LICENSE Version 1.1") == 2
    assert "Subject to the terms at https://gsap.com/standard-license" in text


def test_only_gsap_has_a_license_of_its_own():
    """GSAP costs nothing, but it is not open source. It is used in one file, so that it can be replaced."""
    assert {n for n, p in shipped().items() if p["license"] not in FREE} == {"gsap"}
    users = [p.name for p in (UI / "src").rglob("*.ts*") if re.search(r'from "gsap', p.read_text("utf-8"))]
    assert users == ["motion.ts"]


@pytest.mark.parametrize("name", ["package.json"])
def test_every_version_is_exact(name):
    p = json.loads((UI / name).read_text("utf-8"))
    assert all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in (p["dependencies"] | p["devDependencies"]).values())
