from stemsight.plugins.testing import SeparatorContract, load_plugin


class TestPlugin(SeparatorContract):
    plugin_cls = load_plugin(__file__)
