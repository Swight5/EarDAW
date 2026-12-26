import textwrap

import pytest

from stemsight.plugins import API_VERSION, KINDS, ExporterPlugin, SeparatorPlugin
from stemsight.plugins.registry import PluginNotFound, discover

GOOD = """
from stemsight.plugins import SeparatorPlugin
class P(SeparatorPlugin):
    id = "{id}"; version = "1.0"; license = "MIT"; stem_roles = {{"all": "drums"}}; {extra}
    def separate(self, mix, ctx): return {{"all": mix}}
"""


def write(root, kind, folder, code=GOOD, pid=None, extra="", toml_id=None, cls="P"):
    d = root / kind / folder
    d.mkdir(parents=True)
    pid = pid or folder
    (d / "plugin.toml").write_text(f'[plugin]\nid = "{toml_id or pid}"\nclass = "{cls}"\nsummary = "s"\n')
    (d / "__init__.py").write_text(textwrap.dedent(code.format(id=pid, extra=extra)))
    return d


def find(*roots):
    return discover(roots=[(r, "test") for r in roots], entry_points=False)


def test_a_folder_with_a_manifest_is_discovered(tmp_path):
    write(tmp_path, "separators", "mine")
    reg = find(tmp_path)
    assert reg.problems == []
    assert issubclass(reg.get("separators", "mine"), SeparatorPlugin)
    assert reg.list("separators")[0].origin == "test"


def test_plugin_can_import_its_own_sibling_module(tmp_path):
    d = write(tmp_path, "separators", "mine", "from .helper import P\n")
    (d / "helper.py").write_text(GOOD.format(id="mine", extra=""))
    assert find(tmp_path).get("separators", "mine").id == "mine"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(code="raise RuntimeError('boom')"), "boom"),
        (dict(code="import not_a_real_module"), "not_a_real_module"),
        (dict(cls="Missing"), "Missing"),
        (dict(toml_id="other"), "does not match"),
        (dict(extra='api_version = "99"'), "API version"),
        (dict(code="class P: pass"), "SeparatorPlugin"),
        (dict(code="from stemsight.plugins import SeparatorPlugin\nclass P(SeparatorPlugin):\n    id='bad'; version='1'; license='MIT'; stem_roles={{}}"), "abstract"),
    ],
)
def test_one_broken_plugin_is_reported_and_the_rest_still_load(tmp_path, kwargs, message):
    write(tmp_path, "separators", "bad", **kwargs)
    write(tmp_path, "separators", "good")
    reg = find(tmp_path)
    assert [e.id for e in reg.list("separators")] == ["good"]
    assert len(reg.problems) == 1 and message in reg.problems[0].message


def test_malformed_manifest_is_reported(tmp_path):
    d = write(tmp_path, "separators", "bad")
    (d / "plugin.toml").write_text("not = [toml")
    assert "plugin.toml" in find(tmp_path).problems[0].message


def test_duplicate_id_is_an_error_and_never_silently_replaces_the_first(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, "separators", "x", extra="marker = 'first'")
    write(b, "separators", "x", extra="marker = 'second'")
    reg = find(a, b)
    assert reg.get("separators", "x").marker == "first"
    assert "duplicate" in reg.problems[0].message


def test_same_id_in_different_kinds_is_allowed(tmp_path):
    write(tmp_path, "separators", "x")
    write(tmp_path, "exporters", "x", """
from stemsight.plugins import ExporterPlugin
class P(ExporterPlugin):
    id = "x"; version = "1"; license = "MIT"; format_name = "x"
    def export(self, project, dest, ctx): return []
""")
    reg = find(tmp_path)
    assert reg.problems == [] and issubclass(reg.get("exporters", "x"), ExporterPlugin)


def test_unknown_plugin_error_lists_what_exists(tmp_path):
    write(tmp_path, "separators", "mine")
    with pytest.raises(PluginNotFound, match="mine"):
        find(tmp_path).get("separators", "nope")


def test_unknown_kind_folder_is_reported(tmp_path):
    write(tmp_path, "seperators", "typo")
    assert "seperators" in find(tmp_path).problems[0].message


def test_data_only_theme_needs_no_python(tmp_path):
    d = tmp_path / "themes" / "t"
    d.mkdir(parents=True)
    (d / "plugin.toml").write_text('[plugin]\nid = "t"\nversion = "1.0"\nlicense = "MIT"\nsummary = "s"\n')
    colors = {k: "#101010" for k in ("background", "surface", "text", "muted", "accent", "drums", "bass", "chords_harmony",
                                     "melody_lead", "vocals", "sfx_foley", "residual")}
    import json
    (d / "theme.json").write_text(json.dumps({"name": "T", "colors": colors}))
    reg = find(tmp_path)
    assert reg.problems == []
    assert reg.get("themes", "t")().tokens().colors["accent"] == "#101010"
    (d / "theme.json").write_text(json.dumps({"name": "T", "colors": {**colors, "accent": "url(evil)"}}))
    assert "accent" in find(tmp_path).problems[0].message


def test_every_category_ships_a_working_example():
    reg = discover(user_dir=None)
    assert reg.problems == []
    assert {k for k in KINDS if reg.list(k)} == set(KINDS)


def test_api_version_is_declared():
    assert API_VERSION == "1"
