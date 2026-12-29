"""Builds both archives, looks for anything private or stray in them, and installs and runs the wheel in a new environment.

    python tools/check_package.py [FOLDER]
"""

import getpass
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
SHARED = {"runner", "vscode", "root", "user", "codespace"}  # accounts of CI machines and containers. They are words in code, and nobody's name
STRAY = re.compile(r"(^|/)(__pycache__|node_modules|\.git|\.venv|\.DS_Store|\.env|\.[a-z]+_cache|\.claude)(/|$)|\.(pyc|map|tsbuildinfo|onnx\.part)$")


def private_words() -> dict[str, re.Pattern[bytes]]:
    """What must not be in an archive: this account's name, its home folder, and any address in the Git settings."""
    home, name = str(Path.home()), getpass.getuser()
    mail = subprocess.run(["git", "config", "user.email"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    words = {"the home folder": home} | ({} if name in SHARED else {"the account name": name})
    if mail and not mail.endswith(".invalid"):
        words["an e-mail address"] = mail
    found = {what: re.compile(re.escape(word.encode()), re.IGNORECASE) for what, word in words.items() if len(word) > 3}
    return found | {"a path in somebody's home folder": re.compile(rb"(/Users|/home|\\Users)[/\\]+[\w.-]+")}


def contents(archive: Path) -> dict[str, bytes]:
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    with tarfile.open(archive) as t:
        return {m.name.split("/", 1)[-1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}  # type: ignore[union-attr]


def problems(archive: Path) -> list[str]:
    words = private_words()
    out = []
    for name, data in contents(archive).items():
        if STRAY.search(name):
            out.append(f"{archive.name}: {name} does not belong in a package")
        out += [f"{archive.name}: {name} contains {what}" for what, word in words.items() if word.search(data) or word.search(name.encode())]
    return out


def studio(command: Path, folder: Path, env: dict[str, str]) -> list[str]:
    """What the README promises: `stemsight demo`, then `stemsight ui`, with nothing else installed, Node least of all."""
    env = env | {"PATH": f"{command.parent}:/usr/bin:/bin"}
    done = subprocess.run([str(command), "demo", "--quiet", "--output", str(folder)], env=env, capture_output=True, text=True)
    if done.returncode:
        return [f"stemsight demo ended with {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}"]
    server = subprocess.Popen([str(command), "ui", "--allow", str(folder), "--port", "0", "--no-open"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert server.stdout
        said = ""
        for line in server.stdout:
            said += line
            if m := re.search(r"http://127\.0\.0\.1:\d+", line):
                break
        else:
            return [f"stemsight ui did not start: {said[-300:]}"]

        def get(path: str) -> bytes:
            with urllib.request.urlopen(m[0] + path, timeout=20) as r:
                return r.read()

        page = get("/").decode()
        links = re.findall(r'(?:src|href)="(/[^"]+)"', page)
        sizes = [len(get(link)) for link in links]
        projects = json.loads(get("/api/projects"))
        tracks = json.loads(get(f"/api/projects/{projects[0]['project_id']}/scene"))["frame"]["tracks"]
        print(f"stemsight demo and stemsight ui: a page with {len(links)} files, {sum(sizes) / 1e3:.0f} kB, and a project with {len(tracks)} tracks")
        return [] if len(links) >= 3 and min(sizes) > 100 and len(tracks) == 7 else ["the studio does not show the demo"]
    except (OSError, ValueError, LookupError) as e:
        return [f"the studio does not answer as it should: {e!r}"]
    finally:
        server.terminate()
        server.wait(20)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="stemsight-package-") as scratch:
        dist = Path(sys.argv[1] if len(sys.argv) > 1 else scratch).resolve()
        subprocess.run(["uv", "build", "--quiet", "--out-dir", str(dist)], cwd=ROOT, check=True)
        archives = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
        wrong = [p for a in archives for p in problems(a)]
        for a in archives:
            print(f"{a.name}: {a.stat().st_size / 1e6:.1f} MB, {len(contents(a))} files")
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env |= {"HOME": scratch, "STEMSIGHT_OFFLINE": "1", "STEMSIGHT_CONFIG": f"{scratch}/config.toml", "UV_CACHE_DIR": env.get("UV_CACHE_DIR", str(Path.home() / ".cache" / "uv"))}
        venv = Path(scratch) / "venv"
        subprocess.run(["uv", "venv", "--quiet", "--python", "3.12", str(venv)], env=env, check=True)
        subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(venv / "bin" / "python"), str(next(dist.glob("*.whl")))], env=env, check=True)
        for args in (["--version"], ["doctor"], ["plugin", "list"], ["mcp", "--help"]):
            done = subprocess.run([str(venv / "bin" / "stemsight"), *args], cwd=scratch, env=env, capture_output=True, text=True)
            if done.returncode:
                wrong.append(f"stemsight {' '.join(args)} ended with {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}")
        wrong += studio(venv / "bin" / "stemsight", Path(scratch) / "look", env)
    for p in wrong:
        print(f"PROBLEM {p}")
    print("The package is not fit to publish." if wrong else "The package is clean, and it runs in a new environment.")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
