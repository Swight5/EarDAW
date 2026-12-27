import numpy as np
import pytest

from stemsight.plugins import PluginContext, ResourceExhausted
from stemsight.plugins.testing import SeparatorContract, load_plugin, test_audio


class TestPlugin(SeparatorContract):
    plugin_cls = load_plugin(__file__)

    def test_a_smaller_segment_scale_gives_the_network_less_at_once(self, plugin, ctx):
        seen = []
        hook = plugin.model.encoder[0].register_forward_pre_hook(lambda _, x: seen.append(x[0].shape[-1]))
        try:
            for scale in (1.0, 0.5, 0.25, 1.0):
                plugin.separate(test_audio(1.0), PluginContext(ctx.device, ctx.cache_dir, {"segment_scale": scale}))
        finally:
            hook.remove()
        whole = seen[0]
        np.testing.assert_allclose(np.array(seen) / whole, [1, 0.5, 0.25, 1], atol=0.01)

    def test_running_out_of_memory_asks_for_a_smaller_try(self, plugin, ctx, monkeypatch):
        import torch

        monkeypatch.setattr("demucs.apply.apply_model", lambda *_, **__: torch.empty(10**15))
        with pytest.raises(ResourceExhausted):
            plugin.separate(test_audio(1.0), ctx)
