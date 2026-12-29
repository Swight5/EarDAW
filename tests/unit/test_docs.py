"""Documentation that is wrong is worse than none, so the docs are tested like code."""

import ast
import json
import re
import shlex
import tomllib
from pathlib import Path

import pytest
import typer

from stemsight.cli import app

pytest_plugins = ["pytester"]

ROOT = Path(__file__).parents[2]
PAGES = [ROOT / "README.md", ROOT / "THIRD_PARTY_LICENSES.md", *sorted((ROOT / "docs").rglob("*.md")), *sorted((ROOT / "plugins").glob("*/*/README.md"))]
SCHEMAS = ROOT / "src/stemsight/schema"
every_page = pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))


def blocks(page, language):
    """(name after the language, code) of every fenced block."""
    return re.findall(rf"^```{language}(?: +(\S+))?\n(.*?)^```", page.read_text("utf-8"), re.S | re.M)


def slug(heading):
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@every_page
def test_links_lead_somewhere(page):
    text = re.sub(r"^```.*?^```", "", page.read_text("utf-8"), flags=re.S | re.M)
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if "://" in target:
            continue
        path, _, anchor = target.partition("#")
        file = (page.parent / path) if path else page
        if not file.exists() or (anchor and slug(anchor) not in map(slug, re.findall(r"^#+ (.+)$", file.read_text("utf-8"), re.M))):
            broken.append(target)
    assert broken == []


@every_page
def test_commands_and_their_options_exist(page):
    program = typer.main.get_command(app)
    for _, code in blocks(page, "(?:bash|sh|console)"):
        for line in code.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            if "stemsight" not in words[:3]:
                continue
            words, command = words[words.index("stemsight") + 1 :], program
            while words and hasattr(command, "commands") and not words[0].startswith("-"):
                command = command.get_command(None, words[0])
                assert command, line
                words = words[1:]
            known = {o for p in command.params for o in (*p.opts, *p.secondary_opts)} | {"--help"}
            if not command.context_settings.get("ignore_unknown_options"):
                assert [w for w in words if w.startswith("-") and w not in known] == [], line


@every_page
def test_codes_and_extras_exist(page):
    text = page.read_text("utf-8")
    source = "".join(f.read_text("utf-8") for d in ("src", "plugins") for f in (ROOT / d).rglob("*.py"))
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["optional-dependencies"]
    assert [c for c in re.findall(r"`([A-Z]{2,}(?:_[A-Z]+)+)`", text) if c not in source] == []
    assert {e for found in re.findall(r"stemsight\[([\w,-]+)\]", text) for e in found.split(",")} <= set(extras)


def names(node):
    """Every property a schema defines."""
    if isinstance(node, dict):
        yield from node.get("properties", {})
        for v in node.values():
            yield from names(v)
    elif isinstance(node, list):
        for v in node:
            yield from names(v)


def test_every_field_of_every_schema_is_explained():
    text = (ROOT / "docs/SCHEMA.md").read_text("utf-8")
    fields = {n for f in SCHEMAS.glob("*.schema.json") for n in names(json.loads(f.read_text()))}
    assert len(fields) > 80 and sorted(n for n in fields if f"`{n}`" not in text) == []


def test_every_diagnostic_code_is_explained():
    text = (ROOT / "docs/SCHEMA.md").read_text("utf-8")
    used = set()
    for file in (ROOT / "src").rglob("*.py"):
        used |= set(re.findall(r'(?:code=|(?:note|_note|say)\(\s*"(?:info|warning|error)",\s*)"([A-Z][A-Z0-9_]+)"', file.read_text("utf-8")))
    assert len(used) > 12 and sorted(c for c in used if f"`{c}`" not in text) == []


def test_every_bundled_plugin_explains_itself():
    folders = [p.parent for p in (ROOT / "plugins").glob("*/*/plugin.toml")]
    assert len(folders) >= 10 and [str(f) for f in folders if not (f / "README.md").exists()] == []


def test_the_example_in_the_schema_guide_prints_what_it_says(tmp_path, monkeypatch, capsys):
    from stemsight.plugins.testing import sample_analysis
    from stemsight.project import save_project

    save_project(sample_analysis(), tmp_path / "song.stemsight")
    monkeypatch.chdir(tmp_path)
    page = ROOT / "docs/SCHEMA.md"
    exec(dict(blocks(page, "python"))["example.py"], {})
    assert capsys.readouterr().out == dict(blocks(page, "text"))["output"]


def test_the_example_in_the_plugin_guide_works(pytester):
    from stemsight.plugins.registry import discover

    page = ROOT / "docs/BUILDING_A_PLUGIN.md"
    files = {name: code for lang in ("toml", "python") for name, code in blocks(page, lang) if name}
    assert set(files) == {"plugin.toml", "__init__.py", "test_plugin.py"}
    folder = pytester.path / "plugins/exporters/csv_events"
    folder.mkdir(parents=True)
    for name, code in files.items():
        (folder / name).write_text(code, "utf-8")
    result = pytester.runpytest_inprocess(str(folder), "-p", "no:cacheprovider")
    counts = result.parseoutcomes()
    assert counts.get("passed", 0) >= 5 and set(counts) == {"passed"}
    found = discover([(pytester.path / "plugins", "user")], entry_points=False)
    assert found.problems == [] and [e.id for e in found.list()] == ["csv_events"]


def outline(source):
    """What a plugin author builds on: constants, and each class with its bases, fields and method signatures."""
    out = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            out[ast.unparse(node.targets[0])] = ast.unparse(node.value)
        elif isinstance(node, ast.AnnAssign) and node.value:
            out[ast.unparse(node.target)] = ast.unparse(node.value)
        elif isinstance(node, ast.ClassDef):
            fields = {ast.unparse(i.target): (ast.unparse(i.annotation), i.value and ast.unparse(i.value)) for i in node.body if isinstance(i, ast.AnnAssign)}
            methods = {
                i.name: (ast.unparse(i.args), i.returns and ast.unparse(i.returns), [ast.unparse(d) for d in i.decorator_list])
                for i in node.body
                if isinstance(i, ast.FunctionDef) and not i.name.startswith("__")
            }
            out[node.name] = ([ast.unparse(b) for b in node.bases], fields, methods)
    return out


def test_the_plugin_interface_in_the_architecture_is_the_real_one():
    shown = outline(dict(blocks(ROOT / "docs/ARCHITECTURE.md", "python"))["base.py"])
    real = outline((ROOT / "src/stemsight/plugins/base.py").read_text("utf-8"))
    assert len(real) > 20 and {k: v for k, v in real.items() if shown.get(k) != v} == {} and set(shown) == set(real)


def test_the_tools_for_agents_in_the_architecture_are_the_real_ones():
    from stemsight.mcp.tools import Tools
    from stemsight.service import SceneService

    text = (ROOT / "docs/ARCHITECTURE.md").read_text("utf-8")
    told = dict(re.findall(r"^\| `([a-z_]+)\(([^)`]*)\)` \|", text, re.M))
    real = {t.name: ", ".join(n + ("" if f.is_required() else "?") for n, f in t.args.model_fields.items()) for t in Tools(SceneService()).all()}
    sort = lambda tools: {name: sorted(filter(None, args.split(", "))) for name, args in tools.items()}  # noqa: E731
    assert sort(told) == sort(real)


def test_every_test_named_in_the_docs_exists():
    known = {f.name: set(re.findall(r"^\s*(?:def|class) (\w+)", f.read_text("utf-8"), re.M)) for d in ("tests", "plugins") for f in (ROOT / d).rglob("test_*.py")}
    named = {m for page in PAGES for m in re.findall(r"`(test_\w+\.py)(?:::(\w+))?`", page.read_text("utf-8"))}
    assert len(named) > 20 and [f"{f}::{name}" for f, name in sorted(named) if f not in known or (name and name not in known[f])] == []


@pytest.mark.parametrize("page", ["README.md", "docs/ARCHITECTURE.md"])
def test_the_agent_view_is_what_the_program_prints(page):
    from stemsight.plugins.testing import sample_analysis
    from stemsight.views import compact

    assert dict(blocks(ROOT / page, "text"))["view"] == compact(sample_analysis().scene) + "\n"
