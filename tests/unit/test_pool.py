import pytest

from stemsight.plugins import Plugin, PluginContext
from stemsight.plugins.pool import Pool


@pytest.fixture
def log():
    return []


@pytest.fixture
def plugin(log):
    class P(Plugin):
        id, version, license = "p", "1", "MIT"

        def open(self, ctx):
            log.append(f"open {ctx.device}")

        def close(self):
            log.append("close")

    return P


def ctx(tmp_path, device="cpu"):
    return PluginContext(device, tmp_path)


def test_by_default_every_use_opens_and_closes(plugin, log, tmp_path):
    pool = Pool()
    for _ in range(2):
        with pool.use(plugin, ctx(tmp_path)) as p:
            assert isinstance(p, plugin)
    assert log == ["open cpu", "close"] * 2


def test_a_keeping_pool_opens_once_per_device_and_closes_at_the_end(plugin, log, tmp_path):
    pool, seen = Pool(keep=True), []
    for device in ("cpu", "cpu", "mps", "cpu"):
        with pool.use(plugin, ctx(tmp_path, device)) as p:
            seen.append(p)
    assert log == ["open cpu", "open mps"] and seen[0] is seen[1] is seen[3] is not seen[2]
    pool.close()
    pool.close()
    assert log[2:] == ["close", "close"]


def test_a_plugin_that_failed_is_not_used_again(plugin, log, tmp_path):
    pool = Pool(keep=True)
    with pytest.raises(ZeroDivisionError), pool.use(plugin, ctx(tmp_path)):
        1 / 0  # noqa: B018
    with pool.use(plugin, ctx(tmp_path)):
        pass
    assert log == ["open cpu", "close", "open cpu"]


def test_a_failure_to_close_is_told_and_never_hides_the_real_error(plugin, tmp_path):
    def close(self):
        raise OSError("stuck")

    plugin.close, told = close, []
    with pytest.raises(ZeroDivisionError), Pool().use(plugin, ctx(tmp_path), told.append):
        1 / 0  # noqa: B018
    assert told == ["p: OSError: stuck"]
    pool = Pool(keep=True)
    with pool.use(plugin, ctx(tmp_path)):
        pass
    assert pool.close() == ["p: OSError: stuck"]


def test_other_things_worth_keeping(tmp_path):
    made = []
    keep, not_keep = Pool(keep=True), Pool()
    for pool in (keep, keep, not_keep, not_keep):
        pool.value("net", lambda: made.append(1))
    assert len(made) == 3
