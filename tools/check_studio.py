"""Uses the studio like a person would, in a real browser: `stemsight demo`, `stemsight ui`, and playwright-cli.

    python tools/check_studio.py [--stemsight PATH] [--shots FOLDER] [use live snap speed]

Needs playwright-cli (npm install -g @playwright/cli) and Chrome. The microphone is never used: the live part plays the demo song.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
PARTS = ("use", "live", "snap", "speed")


def start(stemsight: str, folder: Path, song: Path) -> tuple[subprocess.Popen[str], str]:
    server = subprocess.Popen([stemsight, "ui", "--allow", str(folder), "--port", "0", "--no-open", "--simulate", str(song)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert server.stdout
    said = ""
    for line in server.stdout:
        said += line
        if m := re.search(r"http://127\.0\.0\.1:\d+", line):
            return server, m[0]
    raise SystemExit(f"stemsight ui did not start:\n{said}")


def run(part: str, stemsight: str, made: Path, shots: Path, results: dict[str, dict]) -> None:
    axe = HERE.parent / "ui/node_modules/axe-core/axe.min.js"
    with tempfile.TemporaryDirectory(prefix=f"stemsight-{part}-") as t:
        folder = Path(t).resolve()
        shutil.copytree(made / "demo.stemsight", folder / "demo.stemsight")
        server, url = start(stemsight, folder, made / "demo.wav")
        session = f"-s=stemsight-{part}"
        try:
            subprocess.run(["playwright-cli", session, "open", "--browser=chrome"], cwd=folder, check=True, capture_output=True, text=True, timeout=60)
            settings = {"url": url, "part": part, "shots": str(shots), "axe": axe.read_text("utf-8") if axe.exists() and part == "use" else ""}
            code = folder / "check.js"
            code.write_text((HERE / "check_studio.js").read_text("utf-8").replace("SETTINGS;", json.dumps(settings) + ";", 1), "utf-8")
            done = subprocess.run(["playwright-cli", session, "run-code", f"--filename={code}"], cwd=folder, capture_output=True, text=True, timeout=240)
            found = re.search(r"### Result\s*\n(\{.*\})\s*$", done.stdout.split("### Ran Playwright code")[0], re.S)
            results[part] = json.loads(found[1]) if found else {"checks": [[f"{part} runs to its end", False, (done.stdout + done.stderr)[:1500]]], "numbers": {}}
        finally:
            subprocess.run(["playwright-cli", session, "close"], cwd=folder, capture_output=True, timeout=30)
            server.terminate()
            server.wait(20)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", default=PARTS)
    p.add_argument("--stemsight", default=str(Path(sys.executable).with_name("stemsight")))
    p.add_argument("--shots", type=Path)
    a = p.parse_args()
    begun, results = time.monotonic(), {}
    with tempfile.TemporaryDirectory(prefix="stemsight-studio-") as t:
        made = Path(t).resolve()
        shots = (a.shots or made / "shots").resolve()
        shots.mkdir(parents=True, exist_ok=True)
        subprocess.run([a.stemsight, "demo", "-Q", "-o", str(made)], check=True)
        # the speed is measured alone, so that the other parts do not slow it down
        threads = [threading.Thread(target=run, args=(part, a.stemsight, made, shots, results)) for part in a.parts if part != "speed"]
        for x in threads:
            x.start()
        for x in threads:
            x.join()
        if "speed" in a.parts:
            run("speed", a.stemsight, made, shots, results)
    failed = 0
    for part in a.parts:
        for name, ok, detail in results[part]["checks"] if part in results else [[part, False, "did not run"]]:
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")
        for name, value in results.get(part, {}).get("numbers", {}).items():
            print(f"      {name}: {value}")
    print(f"\n{sum(len(r['checks']) for r in results.values()) - failed} checks passed, {failed} failed, {time.monotonic() - begun:.0f} s")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
