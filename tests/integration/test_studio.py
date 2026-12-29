"""The studio's server as a browser meets it: a real server on a real port, spoken to over HTTP and WebSockets."""

import http.client
import io
import json
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from stemsight.folders import Folders
from stemsight.live.simulate import Simulated
from stemsight.plugins.registry import discover
from stemsight.plugins.testing import sample_analysis
from stemsight.project import save_project
from stemsight.service import SceneService
from stemsight.studio.server import Studio
from tests.unit.test_follow import grow


class Browser:
    def __init__(self, studio):
        self.port = studio.port
        self.origin = f"http://127.0.0.1:{self.port}"

    def __call__(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        if method != "GET" and method != "HEAD":
            headers = {"Origin": self.origin, "X-StemSight": "studio", "Content-Type": "application/json"} | headers
        headers = {k: v for k, v in headers.items() if v is not None}
        c.request(method, path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    def json(self, path, body=None, status=200):
        got, _, data = self("GET" if body is None else "POST", path, body)
        assert got == status, data
        return json.loads(data)

    def live(self, origin="", **k):
        return connect(f"ws://127.0.0.1:{self.port}/api/live", origin=self.origin if origin == "" else origin, open_timeout=5, **k)


def until(ws, *types, seconds=10):
    end, seen = time.monotonic() + seconds, []
    while time.monotonic() < end:
        try:
            m = json.loads(ws.recv(timeout=max(0.01, end - time.monotonic())))
        except TimeoutError:
            break
        seen.append(m)
        if m["type"] in types:
            return m
    raise AssertionError(f"no {types}, only {[(m['type'], m.get('error')) for m in seen]}")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMSIGHT_CONFIG", str(tmp_path / "config.toml"))
    music = tmp_path / "music"
    music.mkdir()
    save_project(sample_analysis(), music / "song.stemsight")
    return music


@pytest.fixture
def make(folder):
    running = []

    def start(**k):
        service = SceneService(discover(entry_points=False, user_dir=None), folders=Folders.of([folder]))
        studio = Studio(service, port=0, **k)
        studio.start()
        running.append(studio)
        return studio, Browser(studio)

    yield start
    for s in running:
        s.stop()


@pytest.fixture
def web(make):
    return make()[1]


SONG = "/api/projects/sample-song-00000000"


class TestReading:
    def test_the_session_says_what_there_is(self, web):
        s = web.json("/api/session")
        assert s["microphone"]["allowed"] is False and s["recording"] is None and s["theme"]["colors"]["background"].startswith("#")
        assert "midi_bundle" in [e["id"] for e in s["exporters"]]

    def test_projects_and_scene(self, web):
        (p,) = web.json("/api/projects")
        assert p["project_id"] == "sample-song-00000000" and "path" in p
        s = web.json(f"{SONG}/scene")
        assert s["frame"]["meta"]["bpm"] == 120 and len(s["events"]["drums"]) == 48 and s["critique"] is None
        assert set(s["events"]) == {t["name"] for t in s["frame"]["tracks"]}

    def test_the_agents_view_keeps_to_its_budget(self, web):
        for n in (600, 4000):
            p = web.json(f"{SONG}/packet?max_tokens={n}")
            assert p["estimated_tokens"] <= n
        assert "<untrusted_speech" in p["text"]
        web.json(f"{SONG}/packet?max_tokens=5", status=422)

    def test_the_overview_is_what_an_agent_gets(self, web):
        got = web.json(f"{SONG}/overview")
        said = json.loads(got["text"])
        assert said["project_id"] == SONG.rsplit("/", 1)[1] and said["tracks"] and got["estimated_tokens"] > 50

    def test_search(self, web):
        assert web.json(f"{SONG}/search?q=snare%20hits%20in%20bar%202")["total"] == 2
        assert web.json(f"{SONG}/search?q=%3Cscript%3E")["hits"] == []

    def test_peaks(self, web):
        status, head, data = web("GET", f"{SONG}/peaks/drums")
        p = np.frombuffer(data, "<i2").reshape(-1, 2)
        assert status == 200 and len(p) == -(-8 * 22050 // 256) and p.max() > 1000 and head["content-type"] == "application/octet-stream"
        assert len(web("GET", f"{SONG}/peaks/original?first=100")[2]) == len(data) - 400

    @pytest.mark.parametrize("path", ["/api/projects/nothing-here/scene", f"{SONG}/peaks/kazoo", f"{SONG}/audio/kazoo.wav", "/api/nothing", "/nothing.js"])
    def test_what_does_not_exist(self, web, path):
        assert web("GET", path)[0] == 404


class TestSound:
    def test_a_whole_track(self, web, folder):
        status, head, data = web("GET", f"{SONG}/audio/bass.wav")
        x, _ = sf.read(io.BytesIO(data), dtype="float32")
        truth, _ = sf.read(folder / "song.stemsight" / "stems" / "bass.wav", dtype="float32")
        assert status == 200 and head["accept-ranges"] == "bytes" and head["content-type"] == "audio/wav" and np.array_equal(x, truth)

    @pytest.mark.parametrize(("ask", "a", "b"), [("bytes=0-0", 0, 1), ("bytes=100-299", 100, 300), ("bytes=5000-", 5000, None), ("bytes=-64", -64, None), ("bytes=100-99999999", 100, None)])
    def test_ranges(self, web, ask, a, b):
        whole = web("GET", f"{SONG}/audio/original.wav")[2]
        status, head, part = web("GET", f"{SONG}/audio/original.wav", Range=ask)
        assert status == 206 and part == whole[a:b]
        first = a % len(whole)
        assert head["content-range"] == f"bytes {first}-{first + len(part) - 1}/{len(whole)}" and head["content-length"] == str(len(part))

    @pytest.mark.parametrize("ask", ["bytes=999999999-", "bytes=9-3", "bytes=-0"])
    def test_ranges_outside_the_file(self, web, ask):
        status, head, _ = web("GET", f"{SONG}/audio/original.wav", Range=ask)
        assert status == 416 and head["content-range"].startswith("bytes */")

    @pytest.mark.parametrize("ask", ["bytes=0-1,5-6", "lines=1-2", "bytes=a-b", "bytes=-"])
    def test_what_is_no_single_range_gives_the_whole(self, web, ask):
        assert web("GET", f"{SONG}/audio/original.wav", Range=ask)[0] == 200

    def test_head_and_unchanged(self, web):
        status, head, data = web("HEAD", f"{SONG}/audio/drums.wav")
        assert status == 200 and int(head["content-length"]) > 1e6 and data == b""
        assert web("GET", f"{SONG}/audio/drums.wav", If_None_Match=head["etag"])[0] == 304
        assert web("GET", f"{SONG}/audio/drums.wav", Range="bytes=0-9", If_Range='"old"')[0] == 200

    def test_a_jump_is_instant(self, web):
        web("GET", f"{SONG}/audio/original.wav", Range="bytes=0-9")
        took = []
        for k in range(20):
            begun = time.perf_counter()
            web("GET", f"{SONG}/audio/original.wav", Range=f"bytes={k * 50000}-{k * 50000 + 40000}")
            took.append(time.perf_counter() - begun)
        assert sorted(took)[10] < 0.05


class TestSafety:
    def test_it_listens_on_this_computer_only(self, make):
        studio, _ = make()
        assert studio.host == "127.0.0.1" and studio.url == f"http://127.0.0.1:{studio.port}"

    @pytest.mark.parametrize("host", ["evil.example", "evil.example:80", "127.0.0.1.evil.example", "0.0.0.0", ""])
    def test_a_foreign_name_for_this_address_is_refused(self, web, host):
        """DNS rebinding: a website lets its own name point to 127.0.0.1 and would be same-origin with the studio."""
        assert web("GET", "/api/session", Host=host)[0] in (400, 403) and web("GET", "/", Host=host)[0] in (400, 403)

    @pytest.mark.parametrize("site", ["cross-site", "same-site"])
    def test_other_websites_cannot_read_or_embed_anything(self, web, site):
        for path in ("/api/session", f"{SONG}/audio/vocals.wav", f"{SONG}/scene"):
            assert web("GET", path, Sec_Fetch_Site=site)[0] == 403
            assert web("GET", path, Origin="http://localhost:3000")[0] == 403
        assert web("GET", "/api/session", Sec_Fetch_Site="same-origin", Origin=web.origin)[0] == 200

    @pytest.mark.parametrize("change", [{"Origin": "http://evil.example"}, {"Origin": "null"}, {"X_StemSight": None}, {"Content_Type": "text/plain"}])
    def test_other_websites_cannot_do_anything(self, web, change):
        assert web("POST", "/api/listen/start", {}, **change)[0] in (403, 415)

    @pytest.mark.parametrize("origin", ["http://evil.example", "http://localhost:3000", None, "null"])
    def test_other_websites_cannot_open_the_live_connection(self, web, origin):
        with pytest.raises(InvalidStatus) as e, web.live(origin):
            pass
        assert e.value.response.status_code == 403

    def test_localhost_is_a_name_of_this_computer(self, web):
        name = f"http://localhost:{web.port}"
        assert web("GET", "/api/session", Host=f"localhost:{web.port}", Origin=name)[0] == 200
        with web.live(name) as ws:
            assert json.loads(ws.recv(timeout=5))["type"] == "hello"

    def test_headers_keep_the_page_to_itself(self, web):
        head = web("GET", "/api/session")[1]
        assert "default-src 'none'" in head["content-security-policy"] or "default-src 'self'" in head["content-security-policy"]
        assert "unsafe" not in head["content-security-policy"] and "frame-ancestors 'none'" in head["content-security-policy"]
        assert head["x-content-type-options"] == "nosniff" and head["cross-origin-resource-policy"] == "same-origin" and head["referrer-policy"] == "no-referrer"
        assert "access-control-allow-origin" not in head and "server" not in head

    @pytest.mark.parametrize("path", ["../../../etc/passwd", "..%2f..%2fetc%2fpasswd", "%2e%2e/scene.json", "scene.json", "stems/bass.wav", "renders/../scene.json", "/etc/passwd", ".hidden"])
    def test_downloads_come_only_from_the_renders(self, web, path):
        assert web("GET", f"{SONG}/renders/{path}")[0] in (403, 404)

    def test_a_link_out_of_the_project_is_no_download(self, web, folder, tmp_path):
        (tmp_path / "secret.txt").write_text("secret")
        renders = folder / "song.stemsight" / "renders"
        renders.mkdir()
        (renders / "x.txt").symlink_to(tmp_path / "secret.txt")
        (renders / "own.txt").write_text("mine")
        assert web("GET", f"{SONG}/renders/x.txt")[0] == 403 and web("GET", f"{SONG}/renders/own.txt")[2] == b"mine"

    def test_a_stem_that_is_a_link_to_the_outside_does_not_play(self, web, folder, tmp_path):
        stem = folder / "song.stemsight" / "stems" / "bass.wav"
        stem.rename(tmp_path / "bass.wav")
        stem.symlink_to(tmp_path / "bass.wav")
        status, _, data = web("GET", f"{SONG}/audio/bass.wav")
        assert status == 409 and b"outside the project" in data

    def test_errors_do_not_show_their_insides(self, make, monkeypatch):
        studio, web = make()
        monkeypatch.setattr(studio.service, "search", lambda *a, **k: 1 / 0)
        status, _, data = web("GET", f"{SONG}/search?q=x")
        assert status == 500 and b"Zero" not in data and b"Traceback" not in data

    def test_a_huge_request_is_refused(self, web):
        assert web("POST", f"{SONG}/export", {"exporter": "x" * 100_000})[0] == 413


class TestWriting:
    def test_exports_land_in_the_renders_and_can_be_downloaded(self, web, folder):
        made = web.json(f"{SONG}/export", {"exporter": "midi_bundle"})
        assert made["folder"] == "midi_bundle" and "sample-song-00000000.mid" in [f["name"] for f in made["files"]]
        assert (folder / "song.stemsight" / "renders" / "midi_bundle").is_dir()
        assert web("GET", f"{SONG}/renders/midi_bundle/sample-song-00000000.mid")[2][:4] == b"MThd"
        _, head, data = web("GET", f"{SONG}/renders/midi_bundle.zip")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert "sample-song-00000000.mid" in z.namelist() and z.testzip() is None
        assert 'filename="sample-song-00000000-midi_bundle.zip"' in head["content-disposition"]
        assert web.json(f"{SONG}/export", {"exporter": "midi_bundle"})["folder"] == "midi_bundle-2"

    def test_an_unknown_exporter(self, web):
        assert "kazoo" in web.json(f"{SONG}/export", {"exporter": "kazoo"}, status=409)["error"]

    def test_a_solo_of_some_bars(self, web, folder):
        r = web.json(f"{SONG}/render", {"solo": ["bass"], "start_sec": 2, "end_sec": 4})
        assert r["adds_up"] and sf.info(folder / "song.stemsight" / "renders" / r["file"]).duration == pytest.approx(2)


class TestCommand:
    def run(self, folder, *options):
        p = subprocess.Popen([sys.executable, "-m", "stemsight", "ui", "--no-open", "--allow", str(folder), *options], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p, p.stdout.readline()

    def test_it_says_where_it_is_and_ends_with_ctrl_c(self, folder):
        p, said = self.run(folder, "--port", "0")
        try:
            port = int(re.search(r"http://127\.0\.0\.1:(\d+)", said)[1])
            web = Browser(SimpleNamespace(port=port))
            for _ in range(100):
                try:
                    projects = web.json("/api/projects")
                    break
                except ConnectionError:
                    time.sleep(0.05)
            assert len(projects) == 1
            p.send_signal(signal.SIGINT)
            assert p.wait(15) == 0 and p.stderr.read() == ""
        finally:
            p.kill()

    def test_a_port_that_is_taken(self, folder, web):
        p, _ = self.run(folder, "--port", str(web.port))
        assert p.wait(20) == 1 and "cannot be used" in p.stderr.read()

    def test_a_theme_that_is_not_there(self, folder):
        p, _ = self.run(folder, "--port", "0", "--theme", "plaid")
        said = p.stderr.read()
        assert p.wait(20) == 1 and "plaid" in said and "Traceback" not in said


class TestLive:
    def test_a_recording_by_somebody_else_shows_up(self, web, folder):
        """Another program writes into the project, for example an agent's server."""
        with web.live() as ws:
            assert until(ws, "hello")["projects"][0]["project_id"] == "sample-song-00000000"
            ws.send(json.dumps({"type": "watch", "project_id": "sample-song-00000000", "revision": 1}))
            until(ws, "watching")
            grow(folder / "song.stemsight", 2, status="refining")
            assert until(ws, "revision")["revision_id"] == 2
            assert until(ws, "frame")["frame"]["meta"]["refinement_status"] == "refining"
            grow(folder / "song.stemsight", 3, status="locked")
            until(ws, "critique")

    def test_a_new_project_is_announced(self, web, folder):
        with web.live() as ws:
            until(ws, "hello")
            save_project(sample_analysis(), folder / "second.stemsight")
            assert len(until(ws, "projects")["projects"]) == 2

    def test_nonsense_does_not_end_the_connection(self, web):
        with web.live() as ws:
            until(ws, "hello")
            for m in ("{", "[]", '{"type": 5}', '{"type": "watch"}', '{"type": "watch", "project_id": "../x", "revision": 0}', '{"type": "watch", "project_id": "x", "revision": "y"}'):
                ws.send(m)
                assert until(ws, "error")
            ws.send(json.dumps({"type": "watch", "project_id": "sample-song-00000000", "revision": 1}))
            until(ws, "watching")

    def test_the_microphone_stays_off_until_its_owner_allows_it(self, web):
        status, _, data = web("POST", "/api/listen/start", {})
        said = json.loads(data)
        assert status == 403 and said["code"] == "microphone_off" and "allowed = true" in said["error"]

    def test_a_simulated_recording_from_start_to_stop(self, make):
        t = np.arange(44100 * 4) / 44100
        x = np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2).astype(np.float32)
        studio, web = make(simulate=lambda: Simulated(x, 44100, speed=2, name="song.wav"))
        assert web.json("/api/session")["simulated"] == "song.wav"
        with web.live() as ws:
            until(ws, "hello")
            begun = web.json("/api/listen/start", {"speech": False})
            assert until(ws, "listen_started")["project_id"] == begun["project_id"]
            ws.send(json.dumps({"type": "watch", "project_id": begun["project_id"], "revision": 0}))
            first = until(ws, "revision", seconds=30)
            assert first["revision_id"] == 1
            assert web("POST", "/api/listen/start", {})[0] == 409
            assert web.json("/api/listen/hold", {"down": True}) == {"ok": True}
            web.json("/api/listen/hold", {"down": False})
            web.json("/api/listen/stop", {})
            assert until(ws, "listen_finished", seconds=60)["project_id"] == begun["project_id"]
        assert web.json(f"/api/projects/{begun['project_id']}/scene")["frame"]["meta"]["refinement_status"] == "locked"
        assert web("POST", "/api/listen/stop", {})[0] == 409

    def test_many_listeners_cost_nothing_when_they_leave(self, make):
        studio, web = make()
        before = threading.active_count()
        for _ in range(15):
            with web.live() as ws:
                until(ws, "hello")
        time.sleep(0.5)
        assert studio.feed.connections == 0 and threading.active_count() <= before + 2
