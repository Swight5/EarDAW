"""What gets published must not say who made it, or on which computer."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
HOME = re.compile(rb"(?:/Users|/home|\\Users)[/\\]+[A-Za-z0-9_.-]+")


def test_no_file_names_a_home_folder():
    """Tools leave such paths behind. PyTorch, for one, writes the source file of every step into the models it exports."""
    files = [p for p in ROOT.iterdir() if p.is_file()]
    for folder in ("src", "plugins", "docs", "tests", "tools"):
        files += [p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert len(files) > 100
    found = {str(p.relative_to(ROOT)): sorted(set(HOME.findall(p.read_bytes())))[:3] for p in files}
    assert not {name: paths for name, paths in found.items() if paths}
