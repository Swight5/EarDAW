import numpy as np
import pytest

from stemsight.dsp.blocks import process_blocks


@pytest.mark.parametrize("n", [1, 99, 100, 119, 120, 121, 200, 219, 220, 221, 500, 1007])
def test_identity_filter_returns_the_input_for_any_length(n):
    x = np.random.default_rng(n).standard_normal((2, n)).astype(np.float32)
    np.testing.assert_allclose(process_blocks(x, lambda c, s: {"y": c}, 100, 20)["y"], x, atol=1e-6)


def test_filter_receives_the_absolute_start():
    x = np.arange(500, dtype=np.float32)[None]
    process_blocks(x, lambda c, s: {"y": c * (c[0, 0] == s)}, 100, 20)
    y = process_blocks(x, lambda c, s: {"y": c * float(c[0, 0] == s)}, 100, 20)["y"]
    np.testing.assert_allclose(y, x, atol=1e-4)
