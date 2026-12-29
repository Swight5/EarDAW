# Building a plugin

A plugin is one folder with three small files. You can add a separator, a sound classifier, an export format, a live
connection, a command, a theme or a speech recognizer without touching StemSight itself.

| Kind (folder name) | Base class | What it does | How it runs | Copy this one |
|---|---|---|---|---|
| `exporters` | `ExporterPlugin` | Writes a project in another format | `stemsight export PROJECT --format ID` | [midi_bundle](../plugins/exporters/midi_bundle/README.md) |
| `classifiers` | `ClassifierPlugin` | Names a sound | Always, with every other classifier | [spectral_rules](../plugins/classifiers/spectral_rules/README.md) |
| `separators` | `SeparatorPlugin` | Splits a mix into stems | `stemsight analyze FILE --separator ID` | [dsp_hpss](../plugins/separators/dsp_hpss/README.md) |
| `asr_dictation` | `TranscriberPlugin` | Turns speech into words | `stemsight analyze FILE --transcriber ID` | [faster_whisper](../plugins/asr_dictation/faster_whisper/README.md) |
| `connectors` | `ConnectorPlugin` | Tells another program what is going on, or gives agents new tools | `stemsight analyze FILE --connect ID`, `stemsight mcp` | [jsonl_stream](../plugins/connectors/jsonl_stream/README.md), [earshot_bridge](../plugins/connectors/earshot_bridge/README.md) |
| `commands` | `CommandPlugin` | Adds `stemsight YOURNAME` | By its name | [doctor](../plugins/commands/doctor/README.md) |
| `themes` | none, just JSON | Colors for the Studio UI | In the UI, which comes in Phase 4 | [midnight](../plugins/themes/midnight/README.md) |

## A complete example

This exporter writes every event as one row of a CSV file. Make the folder `plugins/exporters/csv_events/` with these files.

`plugin.toml` tells StemSight what is in the folder without running it:

```toml plugin.toml
[plugin]
id = "csv_events"
class = "CsvEvents"
summary = "Every event as one row of a CSV file"
```

`__init__.py` holds the plugin:

```python __init__.py
import csv

from stemsight.plugins import ExporterPlugin


class CsvEvents(ExporterPlugin):
    id = "csv_events"
    version = "1.0.0"
    license = "MIT"
    format_name = "CSV"

    def export(self, project, dest, ctx):
        path = dest / "events.csv"
        with open(path, "w", newline="", encoding="utf-8") as file:
            rows = csv.writer(file)
            rows.writerow(["track", "type", "start_sec", "end_sec", "confidence"])
            for track in project.scene.tracks:
                for e in track.events:
                    rows.writerow([track.name, e.type, round(e.start_sec, 3), round(e.end_sec, 3), e.confidence])
        return [path]
```

`test_plugin.py` gets you the contract tests for free. Add at least one test of what your plugin is for:

```python test_plugin.py
from stemsight.plugins.testing import ExporterContract, load_plugin


class TestPlugin(ExporterContract):
    plugin_cls = load_plugin(__file__)

    def test_one_row_per_event(self, plugin, ctx, project, tmp_path):
        (path,) = plugin.export(project, tmp_path, ctx)
        events = sum(len(track.events) for track in project.scene.tracks)
        assert len(path.read_text("utf-8").splitlines()) == events + 1
```

Try it:

```bash
uv run pytest plugins/exporters/csv_events
uv run stemsight plugin list --kind exporters
uv run stemsight export song.stemsight --format csv_events -o out
```

Add a short `README.md` that says what it does, what it needs and what it cannot do. That is all.

## What the contract tests check

| Class | Checks |
|---|---|
| all of them | The ID is valid; `close()` is safe at any time; downloads are pinned to a checksum and mention their license |
| `SeparatorContract` | Every stem has the mix's exact shape and rate, no NaN, silence stays silent, the same input gives the same output, very short audio works, and the residual rule holds |
| `ClassifierContract` | Labels are the ones you declared, confidences lie between 0 and 1, spans lie inside the audio |
| `ExporterContract` | Files land inside `dest`, are not empty, and the project itself is unchanged |
| `ConnectorContract` | `stop()` is safe without `start()`, and tools for agents have a description, strict arguments and complete answers |
| `CommandContract` | It has a valid name and a help text |
| `ThemeContract` | Every color is there and looks like `#1a2b3c` |
| `TranscriberContract` | Code and weights are MIT or Apache-2.0; no speech in means no text out |

`stemsight.plugins.testing` also has material for your own tests. `test_audio()` is a short chord with a pulse and noise.
`sample_analysis()` is a finished four-bar project whose content is known exactly: 48 drum hits, 16 bass notes, the chords
Em, G, D and A, five sung words, a door and one unexplained hiss. The `project` fixture of `ExporterContract` is that project.

## Rules for each kind

- **Separators** return 32-bit float stems and map each one to a track with `stem_roles`. Never compute the residual:
  StemSight does that from the saved files. Set `method = "dsp"` if you use no neural network. `mix.samples` is read-only.
- **Classifiers** list every label they can give in `labels`. A label becomes a sound's name from a confidence of 0.25. If your
  labels describe a shape ("Impact") and not a source ("Door"), set `describes_shape_only = True`. They then help to
  describe an unknown sound but never pass as its name. Do not guess who is speaking.
- **Exporters** write only inside `dest` and return the paths. `project` has `scene`, `critique`, `original()` and
  `audio(track)`. See [the project format](SCHEMA.md).
- **Connectors** call `service.subscribe(listener)` in `start` and leave again in `stop`. The listener gets a dictionary with a
  `type` and must not block for long. If it fails, StemSight notes the problem and finishes the analysis.
  A connector can also return `AgentTool`s from `tools`, which `stemsight mcp` then offers to agents. Agents see them even where the plugin
  is unavailable, so describing them must be quick. Forbid unknown arguments, give every field that may be empty the default `None`,
  open projects through `service`, and write new files only to a project's `renders/` folder.
- **Commands** get their arguments as a list and return an exit code: 0 for success, 1 for failure, 2 for wrong usage.
- **Themes** have a `theme.json` and no Python. Leave out `class`, and add `version` and `license` to `plugin.toml`.
- **Transcribers** transcribe only the `regions` they are given, and report times in samples of `audio`. Say with `timing`
  whether word times come from the model or are estimated. Bundled ones need MIT or Apache-2.0 for code *and* weights.
  StemSight itself works out who sang or spoke how: pitch, pace, emphasis, and spoken or sung.

## The context

Every call gets a `ctx`:

| Field | Use |
|---|---|
| `ctx.device` | `"cpu"`, `"mps"` or `"cuda"`. Use this one and no other |
| `ctx.config` | Settings from `--set NAME=VALUE`. Values are text |
| `ctx.cache_dir` | The only place for downloads |
| `ctx.progress(0.5)` | Shows how far you are |
| `ctx.cancelled()` | Stop early when it turns true |
| `ctx.logger` | For debugging. Never print |

## When something goes wrong

Raise the error that fits, and StemSight does the rest. Recorded audio is never lost: what no separator takes stays in the
residual track.

| Raise | When | What StemSight does |
|---|---|---|
| `PluginUnavailable` | A package, model or device is missing | Notes why and uses the next plugin |
| `ResourceExhausted` | Out of memory | Tries again with `ctx.config["segment_scale"]` at 0.5, then 0.25, then on the next device, then with the next plugin |
| anything else | A bug | Notes the crash and uses the next plugin |

A stem of the wrong length or with NaN in it counts as a failure too.

`availability(ctx)` answers whether the plugin can run here. It must be quick, and it must not download anything. If your
plugin needs model files, return them from `downloads(ctx)` as `Weight` objects with URL, SHA-256, size and license.
StemSight then lists them and asks before the first run. Fetch them in `open` with `stemsight.models.weights.fetch`.

## Good to know

- Import heavy packages inside your methods, not at the top of the file. StemSight looks at every plugin at each start, and
  `stemsight --help` should stay quick.
- Your folder may have the same name as the package it uses.
- Two plugins of a kind cannot share an ID. The second one is reported and not loaded.
- Core has no GPL or AGPL dependencies, and bundled plugins should not add any.

## Where plugins are loaded from

1. Installed Python packages with an entry point:
   ```toml
   [project.entry-points."stemsight.exporters"]
   csv_events = "my_package:CsvEvents"
   ```
2. The `plugins/` folder of this repository.
3. `~/.stemsight/plugins/<kind>/<name>/` on your own computer.

A plugin is a program with full access to your computer, so install only what you trust. StemSight never loads one from a
project folder. Opening somebody else's project is safe.
