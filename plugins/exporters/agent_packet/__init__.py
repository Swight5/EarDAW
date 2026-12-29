"""What an agent gets to see of a recording, as files: to paste into a chat, or to keep with a bug report."""

from stemsight.plugins import ExporterPlugin, PluginError
from stemsight.views import context_packet
from stemsight.views.packet import LEAST

MOST = 200_000


class AgentPacket(ExporterPlugin):
    id = "agent_packet"
    version = "1.0.0"
    license = "MIT"
    format_name = "Context packet for agents"

    def export(self, project, dest, ctx):
        asked = ctx.config.get("max_tokens", 4000)
        try:
            budget = int(str(asked))
        except ValueError:
            budget = 0
        if not LEAST <= budget <= MOST:
            raise PluginError(f"max_tokens must be a number between {LEAST} and {MOST}, not {asked!r}")
        packet = context_packet(project.scene, project.critique, budget)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "context.md").write_text(packet.text + "\n", "utf-8")
        (dest / "context.json").write_text(packet.model_dump_json(indent=2) + "\n", "utf-8")
        return [dest / "context.md", dest / "context.json"]
