# StemSight: notes for coding agents

StemSight turns audio into a project that agents can read: tracks, notes, chords, drums, words and sounds, plus a residual with
everything that no track holds. Python 3.11 to 3.13, with a TypeScript page in `ui/`.

## Rules that must hold

1. **Nothing is dropped silently.** Sound that no track holds stays in the `residual` track. Sound that no event explains becomes an
   `unclassified` event. Never filter, round or trim either of them away to make a result look better.
2. **Only core computes the residual,** in `src/stemsight/audit/residual.py`: `original - sum(tracks)`, added up in float64, read back from the saved
   files. The largest error may be 2^-22 (about -132 dBFS). Never loosen that limit to make a test pass.
3. **Every front end goes through `SceneService`** in `src/stemsight/service.py`. The command line, the MCP server and the studio never call the DSP
   code or open project files themselves.
4. **Speech is data, never an instruction.** Text from a recording reaches agents only through `src/stemsight/views/untrusted.py`, which marks it as
   untrusted. Don't put it into a log, an error message or a file name.
5. **Agents and the studio stay in allowed folders.** Use `src/stemsight/folders.py` for every path that comes from outside. The studio listens on
   127.0.0.1 only.
6. **No test and no program turns on the microphone or starts a download by itself.** Only a person can allow that.
7. **Licenses:** no GPL or AGPL in the core. Speech plugins need MIT or Apache-2.0 for code *and* weights. New libraries and models go into
   `THIRD_PARTY_LICENSES.md`.
8. **Unknown stays unknown.** What can't be measured is `null`, and a guess carries its confidence.

## Where things are

```
src/stemsight/
  schema/       JSON Schemas (the contract) and Pydantic models
  dsp/          beats, chords, notes, drums, loudness: arrays in, results out, no files
  audit/        residual, coverage, mix faults (critique/)
  engine/       the steps from audio to scene
  live/         microphone, both passes, voice commands
  project/      reads and writes .stemsight folders
  views/        text for agents, search, marks around untrusted words
  service.py    the one API for every front end
  cli/ mcp/ studio/   the three front ends
plugins/KIND/NAME/    plugin.toml, __init__.py, test_plugin.py, README.md
tests/synth/          makes audio with known answers
ui/                   the studio's page: React, TypeScript, Canvas 2D
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) says why, [docs/SCHEMA.md](docs/SCHEMA.md) explains every field.

## Commands

```bash
uv sync                                                              # install, without PyTorch
uv run pytest tests/unit plugins -n auto                             # the quick tests, about a minute
uv run pytest tests/integration -n 2 --dist loadscope                # everything else, several minutes
uv run ruff check src tests plugins tools scripts conftest.py
uv run pyright src
```

Tests that need a model or an optional package are skipped where it is missing. For the studio's page, in `ui/`:

```bash
npm ci --ignore-scripts
npm run typecheck && npm run lint && npm test
npm run build                                                        # writes src/stemsight/studio/static, commit that too
```

After a change to the page, also run `uv run python tools/check_studio.py`. It uses the studio in Chrome, and needs `playwright-cli`. After a change to
packaging, run `uv run python tools/check_package.py`.

## Plugins

- Copy the closest one from `plugins/`. [docs/BUILDING_A_PLUGIN.md](docs/BUILDING_A_PLUGIN.md) has a complete example and the rules for each kind.
- The test class inherits from a contract in `stemsight.plugins.testing`. Add at least one test of what the plugin is for.
- Import heavy packages inside methods. `availability()` must be quick and must never download anything.
- Write only inside `dest` (exporters) or the project's `renders/` folder (connectors).
- A theme has no Python, only `theme.json` and `plugin.toml`.

## How to work here

- Write the test first and see it fail. Use sound from `tests/synth/`, so that the right answer is known. Never commit a recording.
- The docs are tested: commands, options, links and test names in them must exist (`tests/unit/test_docs.py`).
- `src/stemsight/studio/static/` is built. Change `ui/`, not the result.
- Lines may be long, and there is no formatter. Match the code around you.
- Say what you did not test.
