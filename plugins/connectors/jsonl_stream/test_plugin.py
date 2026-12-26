import json

from stemsight.plugins import PluginContext
from stemsight.plugins.registry import Registry
from stemsight.plugins.testing import ConnectorContract, load_plugin
from stemsight.service import SceneService


class TestPlugin(ConnectorContract):
    plugin_cls = load_plugin(__file__)

    def test_every_message_becomes_one_line(self, tmp_path):
        service, path = SceneService(Registry(), tmp_path), tmp_path / "out" / "messages.jsonl"
        plugin = self.plugin_cls()
        plugin.start(service, PluginContext("cpu", tmp_path, {"jsonl_path": str(path)}))
        service.publish("analysis_started", source="Tür\n.wav")
        service.publish("analysis_progress", stage="separating", fraction=0.5)
        assert len(path.read_text("utf-8").splitlines()) == 2, "lines are written at once, so another program can follow along"
        plugin.stop()
        service.publish("too_late")
        first, second = (json.loads(line) for line in path.read_text("utf-8").splitlines())
        assert first.pop("time").endswith("Z") and first == {"type": "analysis_started", "source": "Tür\n.wav"}
        assert second["fraction"] == 0.5 and service.problems == []

    def test_without_a_path_it_writes_to_standard_output(self, tmp_path, capsys):
        service = SceneService(Registry(), tmp_path)
        plugin = self.plugin_cls()
        plugin.start(service, PluginContext("cpu", tmp_path))
        service.publish("ping")
        plugin.stop()
        assert json.loads(capsys.readouterr().out)["type"] == "ping"
