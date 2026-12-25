from stemsight.plugins.testing import ThemeContract, load_plugin


class TestPlugin(ThemeContract):
    plugin_cls = load_plugin(__file__)
