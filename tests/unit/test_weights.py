import dataclasses
import hashlib
import http.server
import threading

import pytest

from stemsight.models import weights
from stemsight.models.weights import MANIFEST, Weight, WeightError, fetch, fetch_folder, folder_is_cached

DATA = bytes(range(256)) * 4000  # 1 MB


@pytest.fixture(autouse=True)
def online(monkeypatch):
    """These tests download from a server on this computer."""
    monkeypatch.delenv("STEMSIGHT_OFFLINE", raising=False)


@pytest.fixture
def server():
    state = {"cuts": 0, "data": DATA, "requests": []}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            state["requests"].append(start)
            body = state["data"][start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["cuts"] > 0:
                state["cuts"] -= 1
                self.wfile.write(body[: len(body) // 2])
                self.connection.close()
            else:
                self.wfile.write(body)

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{s.server_port}/w.bin"
    yield state
    s.shutdown()


def weight(url, data=DATA):
    return Weight("w", url, hashlib.sha256(data).hexdigest(), len(data), "MIT", "")


def test_download_is_verified_then_reused_from_cache(tmp_path, server):
    p = fetch(weight(server["url"]), tmp_path, retry_delay=0)
    assert p.read_bytes() == DATA
    assert fetch(weight(server["url"]), tmp_path) == p and len(server["requests"]) == 1


def test_a_dropped_connection_resumes_where_it_stopped(tmp_path, server):
    server["cuts"] = 2
    assert fetch(weight(server["url"]), tmp_path, retry_delay=0).read_bytes() == DATA
    assert len(server["requests"]) == 3 and server["requests"][1] > 0


def test_a_slow_flaky_download_never_gives_up_while_it_makes_progress(tmp_path, server):
    server["cuts"] = 9  # far more drops than the attempt limit
    assert fetch(weight(server["url"]), tmp_path, attempts=2, retry_delay=0).read_bytes() == DATA


def test_a_model_folder_fetches_each_of_its_files(tmp_path, server, monkeypatch):
    w = weight(server["url"])
    monkeypatch.setattr(weights, "MANIFEST", {n: dataclasses.replace(w, name=n) for n in ("m/a.bin", "m/b.bin", "other/c.bin")})
    assert not folder_is_cached("m", tmp_path)
    folder = fetch_folder("m", tmp_path, retry_delay=0)
    assert sorted(p.name for p in folder.iterdir()) == ["a.bin", "b.bin"]
    assert folder_is_cached("m", tmp_path) and not folder_is_cached("other", tmp_path)
    with pytest.raises(KeyError):
        fetch_folder("missing", tmp_path)


def test_wrong_content_is_rejected_and_never_cached(tmp_path, server):
    server["data"] = DATA[:-1] + b"\0"
    with pytest.raises(WeightError, match="checksum"):
        fetch(weight(server["url"]), tmp_path, retry_delay=0)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_truncated_cache_file_is_replaced(tmp_path, server):
    p = fetch(weight(server["url"]), tmp_path, retry_delay=0)
    p.write_bytes(DATA[:1000])
    assert fetch(weight(server["url"]), tmp_path, retry_delay=0).read_bytes() == DATA


def test_persistent_failure_says_what_and_where(tmp_path, server):
    server["cuts"] = 99
    server["data"] = b""
    with pytest.raises(WeightError, match="w.bin"):
        fetch(weight(server["url"]), tmp_path, attempts=2, retry_delay=0)


def test_offline_mode_never_touches_the_network(tmp_path, server, monkeypatch):
    monkeypatch.setenv("STEMSIGHT_OFFLINE", "1")
    with pytest.raises(WeightError, match="offline"):
        fetch(weight(server["url"]), tmp_path)
    assert server["requests"] == []


def test_every_manifest_entry_is_pinned_and_states_its_license():
    for w in MANIFEST.values():
        assert len(w.sha256) == 64 and w.size > 0 and w.url.startswith("https://")
        assert w.license or "not state" in w.license_note
