import pytest

from stemsight.plugins.base import THEME_COLORS
from stemsight.plugins.testing import ThemeContract, load_plugin


def brightness(color):
    """Relative luminance as defined by WCAG 2."""
    values = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in values)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    dark, light = sorted((brightness(a), brightness(b)))
    return (light + 0.05) / (dark + 0.05)


class TestPlugin(ThemeContract):
    plugin_cls = load_plugin(__file__)

    @pytest.mark.parametrize("color", [c for c in THEME_COLORS if c not in ("background", "surface")])
    def test_colors_can_be_seen(self, plugin, color):
        """WCAG 2 AA: 4.5:1 for text, 3:1 for shapes such as notes on a track."""
        colors = plugin.tokens().colors
        needed = 4.5 if color in ("text", "muted") else 3.0
        assert min(contrast(colors[color], colors[k]) for k in ("background", "surface")) >= needed
