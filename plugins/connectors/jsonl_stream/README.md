# jsonl_stream

Writes what StemSight is doing as one line of JSON per message, so any program can follow along.

```bash
stemsight analyze song.wav --connect jsonl_stream --set jsonl_path=progress.jsonl
```

Without `jsonl_path`, the lines go to standard output. The file is added to, never overwritten.

```json
{"time": "2026-12-24T12:00:00.000Z", "type": "analysis_progress", "stage": "separating", "fraction": 0.4}
```

| `type` | Other fields |
|---|---|
| `analysis_started` | `source`, `quality` |
| `analysis_progress` | `stage`, `fraction` |
| `analysis_finished` | `project_id`, `path`, `revision_id`, `duration_sec`, `bpm`, `key`, `residual_pct`, `event_coverage_pct`, `events` |
| `analysis_failed` | `source`, `error` |

The messages stay on your computer. They hold file paths, so think before you send them elsewhere.
