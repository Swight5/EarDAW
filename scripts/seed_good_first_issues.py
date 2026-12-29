"""Shows the tickets for new contributors, and creates them on GitHub only when it is told to.

    python scripts/seed_good_first_issues.py                                    # a dry run: lists them, sends nothing
    python scripts/seed_good_first_issues.py --show 3                           # one ticket in full
    python scripts/seed_good_first_issues.py --create --repo OWNER/stemsight    # asks, then creates those that are missing

Creating needs GitHub's program `gh`, signed in. The tickets are in good_first_issues.toml next to this file.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

MANIFEST = Path(__file__).with_name("good_first_issues.toml")


def body(ticket: dict[str, Any]) -> str:
    def lines(mark: str, items: list[str]) -> str:
        return "\n".join(f"{mark} {x}" for x in items)

    files = lines("-", [f"`{f}`" for f in ticket["files"]])
    new = "" if not ticket["new_files"] else f"\n\nNew:\n\n{lines('-', [f'`{f}`' for f in ticket['new_files']])}"
    return f"""{ticket["why"]}

## Where to look

{files}{new}

## A start

{lines("-", ticket["hints"])}

## It is done when

{lines("- [ ]", ticket["done"])}

---
New here? Write "I'll take this" below and begin. [CONTRIBUTING.md](../blob/main/CONTRIBUTING.md) has the commands, and a codespace has everything installed.
Questions are welcome in this issue, and an unfinished pull request is a fine way to ask one.
"""


def gh(*args: str) -> str:
    try:
        done = subprocess.run(["gh", *args], capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("GitHub's program `gh` is not installed: https://cli.github.com") from None
    if done.returncode:
        raise SystemExit(f"gh {' '.join(args[:2])} failed: {done.stderr.strip()}")
    return done.stdout


def create(repo: str, labels: dict[str, str], tickets: list[dict[str, Any]], sure: bool) -> None:
    if not sure:
        if not sys.stdin.isatty():
            raise SystemExit("This makes public issues. Run it in a terminal to be asked, or add --yes.")
        if input(f"Create up to {len(tickets)} public issues in {repo}? Type the name of the repository to go on: ").strip() != repo:
            raise SystemExit("Nothing was created.")
    there = {i["title"] for i in json.loads(gh("issue", "list", "--repo", repo, "--state", "all", "--limit", "1000", "--json", "title"))}
    for name, color in labels.items():
        gh("label", "create", name, "--repo", repo, "--color", color, "--force")
    for t in tickets:
        if t["title"] in there:
            print(f"is there already: {t['title']}")
            continue
        marks = [x for label in t["labels"] for x in ("--label", label)]
        print(gh("issue", "create", "--repo", repo, "--title", t["title"], "--body", body(t), *marks).strip() or f"created: {t['title']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shows the tickets for new contributors. Sends nothing unless --create is given.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--dry-run", action="store_true", help="only list the tickets (this is the default)")
    what.add_argument("--create", action="store_true", help="create the missing ones on GitHub, after asking")
    what.add_argument("--show", type=int, metavar="NUMBER", help="print one ticket in full")
    parser.add_argument("--repo", metavar="OWNER/NAME", help="where to create them")
    parser.add_argument("--yes", action="store_true", help="don't ask before creating")
    args = parser.parse_args()
    data = tomllib.loads(MANIFEST.read_text("utf-8"))
    tickets = data["issue"]

    if args.create:
        if not args.repo or not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo) or "GITHUB_USERNAME" in args.repo:
            parser.error("--create needs the real repository, for example --repo octocat/stemsight")
        create(args.repo, data["labels"], tickets, args.yes)
    elif args.show is not None:
        if not 1 <= args.show <= len(tickets):
            parser.error(f"there are tickets 1 to {len(tickets)}")
        t = tickets[args.show - 1]
        print(f"{t['title']}\n[{', '.join(t['labels'])}]\n\n{body(t)}")
    else:
        for i, t in enumerate(tickets, 1):
            print(f"{i:>2}  {t['area']:<21}{t['title']}")
        print(f"\n{len(tickets)} tickets. This was a dry run, and nothing was sent. --show NUMBER prints one in full.")


if __name__ == "__main__":
    main()
