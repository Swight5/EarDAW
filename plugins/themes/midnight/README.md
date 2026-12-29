# midnight

The default dark theme of the studio, `stemsight ui`. Every track role has its own color. They were checked for people who see red,
green or blue differently, and names and patterns say the same as the colors do.

A theme has no Python. Copy this folder, change the ID in `plugin.toml` and edit the colors in `theme.json`. All of them are required
and look like `#1a2b3c`:

| Color | Use |
|---|---|
| `background`, `surface` | Page and panels. Lines and buttons are mixed from them and `text` |
| `text`, `muted`, `accent` | Text, secondary text, and what is happening now: playhead, loop, selection, warnings |
| `drums`, `bass`, `chords_harmony`, `melody_lead`, `vocals`, `sfx_foley`, `residual` | One per track role |

The test in this folder checks that every color can be seen on `background` and on `surface`: 4.5:1 for `text` and `muted`, 3:1 for the
rest (WCAG 2 AA). Copy it along with the theme.
