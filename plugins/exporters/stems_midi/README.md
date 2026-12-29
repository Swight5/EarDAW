# stems_midi

Writes everything that a DAW needs to rebuild the recording: every stem as 32-bit float WAV, every part as MIDI, and a manifest.

```bash
stemsight export song.stemsight --format stems_midi -o song-stems
```

```text
song-stems/
  stems/drums.wav  bass.wav  …  residual.wav
  midi/song-1a2b3c4d.mid  drums.mid  bass.mid  …
  manifest.json
```

- **Aligned.** Every file begins at the first sample of the recording, so put them all at the start of your timeline.
- **Complete.** `residual.wav` holds what no other stem explains. With all faders at zero, the stems add up to the original. The
  export checks this, and `null_test` in the manifest has the largest error that was found.
- **MIDI** has the same names as the stems. It is described in [midi_bundle](../midi_bundle/README.md).
- `manifest.json` has the tempo, the key, and the size and SHA-256 of every file.
- 32-bit float needs a lot of space: about 21 MB per stem and minute in stereo at 44.1 kHz.
