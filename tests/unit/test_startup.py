"""`stemsight --help` and `stemsight show` are called often, so they must not load the signal-processing stack."""

import subprocess
import sys

import pytest

HEAVY = ("scipy.io", "scipy.signal", "scipy.stats", "scipy.ndimage", "librosa", "numba", "onnxruntime", "torch", "symusic", "soundfile", "pyloudnorm", "sounddevice", "av")


@pytest.mark.parametrize(
    "code",
    [
        "from stemsight.plugins.registry import discover; assert not discover(entry_points=False, user_dir=None).problems",
        "import stemsight.cli, stemsight.service, stemsight.views, stemsight.project",
    ],
)
def test_nothing_heavy_is_loaded_before_it_is_needed(code):
    check = f"import sys; {code}; print(*[m for m in {HEAVY!r} if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == []
