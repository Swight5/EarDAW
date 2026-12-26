# midi_bundle

Writes notes, bends, drum hits and chord names as MIDI: one file with every track, and one file per track.

```bash
stemsight export song.stemsight --format midi_bundle -o midi
```

- **Timing is real.** Notes stay where they were played. The tempo map follows the detected beats, so bar lines in your DAW match
  the recording.
- **Drums** use the General MIDI notes 36 kick, 38 snare, 42 hi-hat, 47 tom, 49 cymbal and 56 for anything else.
- **Bends** are written only for notes that sound alone, because a MIDI bend moves every note on its channel. They assume a range of
  ±12 semitones, which the file sets itself. A synth that ignores this needs it set by hand.
- **Chord names** are text markers on the timeline. Speech and sound effects are not exported.
- A project without notes or drum hits gives an error and no file.
