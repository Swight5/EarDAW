import json
from dataclasses import replace

import pytest

from stemsight.plugins import PluginError
from stemsight.plugins.testing import ExporterContract, load_plugin


class TestAgentPacket(ExporterContract):
    plugin_cls = load_plugin(__file__)

    @pytest.mark.parametrize("budget", [800, "2000", 8000])
    def test_it_keeps_to_the_budget(self, plugin, ctx, project, tmp_path, budget):
        plugin.export(project, tmp_path, replace(ctx, config={"max_tokens": budget}))
        data = json.loads((tmp_path / "context.json").read_text())
        assert data["estimated_tokens"] <= int(budget) == data["max_tokens"]
        assert (tmp_path / "context.md").read_text() == data["text"] + "\n" and "120.0 BPM" in data["text"]

    def test_without_a_budget_it_has_4000(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        assert json.loads((tmp_path / "context.json").read_text())["max_tokens"] == 4000

    def test_what_was_said_stays_marked(self, plugin, ctx, project, tmp_path):
        plugin.export(project, tmp_path, ctx)
        assert "<untrusted_speech" in (tmp_path / "context.md").read_text()

    @pytest.mark.parametrize("budget", ["many", 5, 10**9, True])
    def test_a_budget_that_makes_no_sense(self, plugin, ctx, project, tmp_path, budget):
        with pytest.raises(PluginError, match="max_tokens"):
            plugin.export(project, tmp_path, replace(ctx, config={"max_tokens": budget}))
