"""Which addresses the studio answers. That it really refuses the others is tested in tests/integration/test_studio.py."""

import pytest

from stemsight.studio.guard import Guard

HERE = {"CODESPACES": "true", "CODESPACE_NAME": "fuzzy-bear-x7r2", "GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN": "app.github.dev"}
OURS = "fuzzy-bear-x7r2-8420.app.github.dev"


def answers(env, host, origin, kind="websocket", monkeypatch=None):
    for name in HERE:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    scope = {"type": kind, "method": "GET", "path": "/api/live", "headers": [(b"host", host.encode()), (b"origin", origin.encode())]}
    return Guard(None, 8420).refusal(scope) is None


@pytest.mark.parametrize("kind", ["websocket", "http"])
def test_in_a_codespace_its_own_forwarded_address_is_the_studio_too(monkeypatch, kind):
    assert answers(HERE, OURS, f"https://{OURS}", kind, monkeypatch)
    assert answers(HERE, "localhost:8420", "http://localhost:8420", kind, monkeypatch)


@pytest.mark.parametrize(
    "host",
    ["fuzzy-bear-x7r2-3000.app.github.dev", "other-codespace-8420.app.github.dev", "fuzzy-bear-x7r2-8420.app.github.dev.evil.example", "app.github.dev"],
)
def test_no_other_address_of_github_is(monkeypatch, host):
    assert not answers(HERE, host, f"https://{host}", monkeypatch=monkeypatch)
    assert not answers(HERE, OURS, f"https://{host}", monkeypatch=monkeypatch)
    assert not answers(HERE, OURS, f"http://{OURS}", monkeypatch=monkeypatch)


@pytest.mark.parametrize(
    "env",
    [{}, HERE | {"CODESPACES": "false"}, {k: v for k, v in HERE.items() if k != "CODESPACE_NAME"}, HERE | {"CODESPACE_NAME": "evil.example/"}, HERE | {"GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN": "*"}],
)
def test_outside_a_codespace_only_this_computer_is(monkeypatch, env):
    assert not answers(env, OURS, f"https://{OURS}", monkeypatch=monkeypatch)
    assert answers(env, "127.0.0.1:8420", "http://127.0.0.1:8420", monkeypatch=monkeypatch)
