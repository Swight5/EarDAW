# daw_markers

Brings the shape of a recording into a DAW: its tempo, its sections, its chords and everything that happens in it.

```bash
stemsight export song.stemsight --format daw_markers -o markers
```

| File | Holds |
|---|---|
| `tempo-and-markers.mid` | The tempo of every beat, the time signature, and markers for sections and chords |
| `chord-guide.mid` | The chords as notes to play along with, with the bass note below, at the same tempo |
| `cues.csv` | One line for each section, chord, sound effect, line of speech and unexplained sound, with time, bar, beat and tempo |

- **Import the MIDI file first**, and accept its tempo. The bar lines then match the recording, also where it speeds up or slows
  down. These are standard MIDI files. How much a DAW takes over from them differs: some leave out markers or ask about the tempo,
  and that is what the cue sheet is for. This has been checked by reading the files back, not in FL Studio or Ableton Live.
- **Without a beat** in the recording there is no MIDI with bar lines, only markers at 120 BPM, and the cue sheet has no bars.
- **The cue sheet opens in a spreadsheet.** Text that would be run as a formula gets a `'` in front, because anybody can say anything.
