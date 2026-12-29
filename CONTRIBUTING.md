# Contributing

Thank you for being here. You don't need to know audio, and you don't need to ask before you start.

## Your first pull request

1. Pick an issue labelled [`good first issue`](https://github.com/GITHUB_USERNAME/stemsight/labels/good%20first%20issue) and write "I'll take this" below it. No issue fits?
   Open one, or just send the change if it is small.
2. Get the code. The quickest way is a [codespace](https://codespaces.new/GITHUB_USERNAME/stemsight): it runs in your browser with everything installed. On your own
   computer, you need [uv](https://docs.astral.sh/uv/):

   ```bash
   git clone https://github.com/YOUR_NAME/stemsight && cd stemsight
   uv sync
   uv run stemsight demo
   ```

   On Linux, also run `sudo apt-get install libportaudio2`.
3. Make a branch, make your change, and add a test that fails without it.
4. Check it:

   ```bash
   uv run pytest tests/unit plugins -n auto
   uv run ruff check src tests plugins tools scripts conftest.py
   ```

5. Open the pull request, finished or not. If something is unclear, say so there. A person answers within 24 hours.

If an issue has had no news for a week, somebody else may take it. That is no judgment, just write again when you have time.

## Good to know

- **A plugin is the easiest start.** It is one folder, and its tests come almost for free. [Building a plugin](docs/BUILDING_A_PLUGIN.md) goes through a
  complete one.
- **Tests use sound with known answers.** `tests/synth/` makes songs, drums, voices and effects whose content is known to the sample. Please don't
  add recordings to the repository, not even your own.
- **Skipped tests are fine.** Some need a downloaded model or an optional package. Everything that isn't skipped must pass.
- **The studio needs Node 24.** In `ui/`, run `npm ci --ignore-scripts`, then `npm run dev` next to a running `uv run stemsight ui`. When you are done, run
  `npm run build` and commit what it writes to `src/stemsight/studio/static`.
- **AI agents are welcome.** [CLAUDE.md](CLAUDE.md) and `.cursorrules` tell them the rules. Read what your agent wrote before you send it, because you are the
  one who answers questions about it.

## What we can't take

- Anything that hides sound that was not understood. [What must always hold](docs/ARCHITECTURE.md#1-what-must-always-hold) has the reasons.
- GPL or AGPL libraries in the core, and speech models that are not MIT or Apache-2.0.
- Anything that sends audio away from the user's computer without asking first.

## Everybody counts

Code, docs, tests, ideas, bug reports, and trying StemSight on a computer that nobody has tried yet: all of it gets you onto the list in the
[README](README.md#contributors). A maintainer adds you with your first merged pull request or useful report. If we forget, please say so.

Be kind, assume the other person means well, and criticize the change, not the person. Maintainers remove what is hostile.

By contributing, you agree that your work is published under the [MIT license](LICENSE).
