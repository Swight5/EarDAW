"""What `pip install stemsight` brings along must stay free of GPL and AGPL code, also inside binary wheels."""

import re
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).parents[2]
COPYLEFT = re.compile(r"(?<!L)(A?GPL|Affero|General Public License)", re.I)
LESSER = re.compile(r"(lesser|library) general public license|LGPL", re.I)
# A wheel can carry GPL libraries while its own metadata says BSD. PyAV does: its FFmpeg includes x264 and x265.
GPL_LIBRARIES = re.compile(r"x26[45]|xvid|xavs|davs2|vidstab|rubberband|frei0r|fftw3|libcdio", re.I)


def tree(requirements, extras=("",)):
    """Every installed distribution these requirements pull in."""
    found, todo = {}, [Requirement(r) for r in requirements]
    while todo:
        r = todo.pop()
        if r.marker and not any(r.marker.evaluate({"extra": x}) for x in extras):
            continue
        name = re.sub(r"[-_.]+", "-", r.name).lower()
        if name in found:
            continue
        try:
            found[name] = distribution(name)
        except PackageNotFoundError:
            continue
        todo += [Requirement(q) for q in found[name].requires or []]
    return found


def stated(dist):
    m = dist.metadata
    text = (m.get("License") or "").strip().splitlines()[:1]
    return " | ".join([m.get("License-Expression") or "", *text, *(c for c in m.get_all("Classifier") or [] if c.startswith("License"))])


@pytest.fixture(scope="module")
def core():
    return tree(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])


def test_no_core_package_is_under_the_gpl(core):
    assert len(core) > 20
    assert {n: stated(d) for n, d in core.items() if COPYLEFT.search(LESSER.sub("", stated(d)))} == {}


def test_no_core_wheel_hides_a_gpl_library(core):
    hidden = {n: sorted({Path(str(f)).name for f in d.files or [] if GPL_LIBRARIES.search(Path(str(f)).name)}) for n, d in core.items()}
    assert {n: files for n, files in hidden.items() if files} == {}
