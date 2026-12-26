import librosa
import numpy as np
import pytest

from stemsight.dsp.blocks import band_power


@pytest.mark.filterwarnings("ignore:n_fft")  # from the reference below
@pytest.mark.parametrize("n", [0, 1, 700, 22050, 400_000])
def test_band_power_in_blocks_equals_one_big_transform(n):
    y = np.random.default_rng(0).standard_normal(n).astype(np.float32)
    edges = [2, 10, 40, 41, 300]
    got = band_power(y, 1024, 110, edges, block=512)
    assert got.shape == (4, 1 + n // 110)
    if n:
        whole = np.abs(librosa.stft(y, n_fft=1024, hop_length=110)) ** 2
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            assert np.allclose(got[i], whole[a:b].sum(0), rtol=1e-3, atol=1e-3)
