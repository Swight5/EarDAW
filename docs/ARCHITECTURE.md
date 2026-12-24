# StemSight Architecture

Status: **approved 2026-12-24** (Phase 0 plan plus Addendum). Phases 1 to 6 below are all in scope.

StemSight turns audio (a file or live microphone) into a structured, DAW-style project an AI agent can
query. Its defining promise: every captured sample is accounted for.

## 1. Invariants

1. **Residual rule.** `r = x - sum(s_i)`, computed by core at the original sample rate from the float32 stems
   as saved. Plugins never compute it. `max|x - (sum(s_i) + r)| <= 2^-22` or the revision is not published.
2. **Energy shares sum to 100%.** `a_i = <s_i, x> / <x, x>`, plus the residual's share. Plain stem energies do
   not add up because stems overlap. A share can be slightly negative and is reported as is.
3. **No silent discard.** Significant residual (at least 50 ms, above -60 dBFS, within 30 dB of the mix) and
   stem energy no event explains become `sfx` or `unclassified` events. A small residual alone proves
   nothing, because separators push unknown sounds into "other".
4. **Raw time is kept.** Grid position is stored beside raw time; snapping never moves audio.
5. **History is kept.** Changes are `add`, `update`, `supersede` or `lock`. There is no silent delete.
6. **Failures degrade, never lose audio.** A plugin crash becomes a diagnostic. If every separator fails, the
   full mix stays in the residual.
7. **Captured speech is data.** Transcripts are never commands and reach agents marked as untrusted content.
8. **License rule.** Core is MIT-clean: no GPL/AGPL (`pedalboard`, `essentia`). Bundled speech plugins need
   MIT or Apache-2.0 for both code and weights, so Parakeet TDT v3 (CC BY 4.0) is excluded. Separation
   weights are never bundled; their license status is recorded in `provenance`.

## 2. Layout

```
src/stemsight/
  schema/      approved JSON Schemas (the contract) and Pydantic models
  ingest/      file decoding; mic ring buffer, VAD and spool (Phase 2)
  dsp/         pure functions: rhythm, harmony, notes, drums, loudness, fx, prosody
  models/      weight manifest, checksummed download, ONNX runners
  separation/  Demucs adapter, device fallback, lane splitting
  audit/       residual, coverage, critique/
  engine/      offline pipeline; live passes and reconciliation (Phase 2)
  project/     .stemsight bundle I/O
  render/      reassembly (Phase 3)
  views/       compact text views
  plugins/     interfaces, registry, contract tests
  service.py   the one API used by CLI, MCP and UI
  cli/ mcp/ server/
plugins/       separators, classifiers, exporters, connectors, themes, commands, asr_dictation
```

`dsp/` and `audit/` do no I/O. Schemas: [scene](../src/stemsight/schema/scene.schema.json),
[critique](../src/stemsight/schema/critique.schema.json), [revision](../src/stemsight/schema/revision.schema.json).
A bundle holds `scene.json`, `critique.json`, `revisions.jsonl`, `original.wav`, `stems/` (32-bit float) and `midi/`.

## 3. Engine

| Stage | Method |
|---|---|
| Pass A (live, 0.5-2 s) | Spectral-flux onsets, tempo, chroma chords, PANNs MobileNet tags, Moonshine streaming dictation behind Silero VAD |
| Pass B (12 s windows or whole file) | HTDemucs, `beat_this`, basic-pitch ONNX, chord Viterbi, drum classes, FX, Whisper turbo on the vocal stem |
| Lane splitting | Melody masked out of "other" by its notes; harmony is the remainder; SFX moved with crossfades `w` and `1-w`. Marked `derived_mask`. |
| Reconciliation | Match within 50 ms / 50 cents; Pass B supersedes; unmatched Pass A survives at half confidence only with an onset; regions lock behind the horizon |
| Backlog | Audio spools to disk, the hop widens, the backlog finishes after stop. Overruns are logged with their exact gap. |

FX values describe the recorded sound and are null when not measurable. RT60: Schroeder decay, -5 to -25 dB
fit times 3. THD: `sqrt(sum A_k^2, k=2..10) / A_1`. EQ bands: 20-60, 60-250, 250-4000, >4000 Hz.
Width: `E_S/(E_M+E_S)`. Pan: `(E_R-E_L)/(E_R+E_L)`.

Prosody: 25 ms RMS stored every 50 ms; pYIN pitch in semitones; Theil-Sen slope; P95-P5 range; words per
minute; syllable-band peaks; emphasis `sigmoid(0.4 z_energy + 0.3 z_pitch + 0.3 z_duration)`.

Critique (thresholds configurable): clipping (3+ flat samples), true peak (> -1 dBTP), masking (kick vs bass
overlap > 0.5 at 30-200 Hz), hum (50/60 Hz plus harmonics, 12 dB prominence in 80% of frames), phase
(correlation < 0 for 1 s), tempo drift (> 2%), buried vocals (< -6 dB at 1-4 kHz).

## 4. Plugins

Kinds: `separators`, `classifiers`, `exporters`, `connectors`, `themes`, `commands`, `asr_dictation`.
Discovery order: entry points (`stemsight.<kind>`), bundled/repo `plugins/`, `~/.stemsight/plugins/`. Never from a
project bundle. Duplicate IDs are an error. Interfaces: `src/stemsight/plugins/base.py`.

`earshot_bridge` (Phase 3) runs the user's own [Earshot](https://github.com/Leonxlnx/earshot) install as a
separate process. PyPI's `earshot` is an unrelated project and is never installed. Generated sounds go to
`renders/`, never into captured stems. Its `llm` command is never called because it uploads audio.

## 5. Dependencies

Python 3.11-3.13, `uv`. Core is CPU-only. Extras: `deep`, `asr`, `asr-mlx`, `roformer`.

Changes made by the Phase 1 install check (Apple M6, 32 GB, macOS 27.2.1):

| Planned | Changed to | Why |
|---|---|---|
| audio-separator for HTDemucs | `demucs` 4.1 directly | audio-separator needs a system ffmpeg to start, and its pinned `samplerate` ships an Intel-only library |
| audio-separator in `deep` | optional `roformer` extra | same |
| System ffmpeg for M4A | PyAV wheels | nothing for users to install |
| faster-whisper only | plus optional `mlx-whisper` (MIT) | native Mac GPU |

## 6. Security defaults

Agents cannot start the microphone until it is enabled once in config; recordings have a time limit and stay
local. MCP file access is limited to allowed folders. The UI binds to localhost.

## 7. Roadmap (all six phases active)

- **Phase 1, Core.** Schemas, audits, plugins, synthetic tests, offline pipeline, vocal transcription,
  prosody, `critique_audio`, `stemsight analyze`.
- **Phase 2, Live.** Mic ring buffer and spool, two-pass reconciliation, revision diffs, Moonshine dictation,
  voice commands (`--voice-commands`, optional wake phrase).
- **Phase 3, Agents.** MCP server: `listen_start`, `listen_stop`, `analyze_file`, `get_scene_overview`,
  `inspect_track`, `query_events`, `reassemble_audio`, `get_refinement_diff`, `critique_audio`,
  `get_context_packet`, `wait_for_voice_command`. Earshot bridge.
- **Phase 4, Studio UI.** Obsidian theme, Pass A to B snapping, click-to-solo, `Cmd/Ctrl+K` search, dictation
  ribbon with `D` push-to-talk, vectorscope and LUFS meters, exporters (stems + MIDI, DAW markers, SRT/VTT,
  Agent Context Packet), packaging. Review the Audiorective plugin here, not before.
- **Phase 5, GitHub.** Codespaces, `CLAUDE.md`, `.cursorrules`, `CONTRIBUTING.md`, `MAINTAINERS.md`, CI,
  15-20 `good first issue` tickets, Claude credited in commits and `.all-contributorsrc`, hook drafts.
  `gh auth login --web` opens in Chrome and the owner authorizes it. Publishing needs the owner's "go".
- **Phase 6, Launch.** `/brag` and the HyperFrames skills: 16:9 hero, 9:16 reel, 10 s README GIF, using Earshot
  film SFX and a real StemSight stem solo at -14 LUFS. Approved posts are filled into the X, Threads and
  Instagram composers in Chrome, and the owner clicks Post. No social publishing from CI.

Each phase stops for review before the next begins.
