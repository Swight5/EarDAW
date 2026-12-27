# Measurements

How accurate and how fast StemSight is, and what nobody has measured yet. Every table comes from one command:

```bash
uv run python tools/measure.py beats drums rooms songs planted speech real
```

Measured on 2026-12-27 with version 0.1.0.dev0 on a Mac with an Apple M6, 12 cores and 32 GB, macOS 27.2.1, Python 3.12. Other programs were
busy at the same time, so the times are upper limits. No other kind of computer has been tested yet.

**F1** weighs what was missed against what was made up. At 1.00, everything was found and nothing was invented.

## 1. Sound with known answers

The program makes this sound itself, so the right answer is known to the sample. It is clean and simple. **Expect less from real
recordings.**

### Beats

| Clicks | Largest tempo error | Largest beat error |
|---|---|---|
| 25 tempos, 60 to 180 BPM | 0.01% | 1 ms |

### Drums

The limits that tell drums apart were chosen on 100 random kits. These are 60 others. The 0.82 is a single kit.

| Drum kits | Mean F1 | Worst kit | kick | snare | hihat | tom | cymbal |
|---|---|---|---|---|---|---|---|
| 60 | 0.99 | 0.82 | 1.00 | 1.00 | 0.96 | 0.99 | 1.00 |

### Reverb

Hits in rooms whose reverberation time is exact, with and without noise in the background.

| Background noise | Rooms, 0.3 to 2.0 s | Median error | Largest error | Not measurable |
|---|---|---|---|---|
| none | 40 | 1.1% | 5.9% | 0 |
| -55 dBFS | 40 | 1.3% | 5.9% | 0 |
| -45 dBFS | 40 | 1.5% | 5.7% | 0 |

### Whole songs

Eight bars of drums, bass and chords.

| Mode | Tempo | Chords right | Bass notes F1 | Chord notes F1 | Kick F1 | Snare F1 | Hi-hat F1 |
|---|---|---|---|---|---|---|---|
| fast | 92 BPM, found 92.0 | 100% | 0.76 | 0.92 | 1.00 | 1.00 | 1.00 |
| fast | 120 BPM, found 120.0 | 100% | 0.79 | 0.92 | 1.00 | 1.00 | 1.00 |
| fast | 150 BPM, found 150.0 | 100% | 0.71 | 0.92 | 1.00 | 1.00 | 1.00 |
| deep | 92 BPM, found 92.0 | 100% | 1.00 | 0.89 | 1.00 | 1.00 | 1.00 |
| deep | 120 BPM, found 120.0 | 100% | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 |
| deep | 150 BPM, found 150.0 | 100% | 0.97 | 0.93 | 1.00 | 1.00 | 1.00 |

`fast` does worst on the bass: where a kick hits at the same moment, it finds low notes late or in two pieces. In both modes, very fast
repeated notes at the bottom of the range, less than about 150 ms apart, are partly missed.

### Sounds that do not belong

One sound that no instrument makes, mixed into such a song at 6.8 s. The question is whether it is reported within 50 ms.

| Mode | Planted sound | Reported | Off by | Other unexplained sounds | Residual | Explained |
|---|---|---|---|---|---|---|
| fast | burst | unclassified, in `sfx_foley` | 10 ms | 4 | 0.00% | 97.3% |
| fast | laser | unclassified, in `sfx_foley` | 0 ms | 4 | 0.00% | 96.0% |
| fast | boom | unclassified, in `drums` | 10 ms | 3 | 0.00% | 98.3% |
| fast | crackle | unclassified, in `drums` | 0 ms | 3 | 0.00% | 98.2% |
| deep | burst | unclassified, in `sfx_foley` | 0 ms | 0 | -0.85% | 99.3% |
| deep | laser | unclassified, in `sfx_foley` | 0 ms | 0 | -0.64% | 97.9% |
| deep | boom | unclassified, in `sfx_foley` | 24 ms | 0 | -0.86% | 99.8% |
| deep | crackle | unclassified, in `sfx_foley` | 0 ms | 0 | -0.76% | 99.3% |

- All of them were reported. None got a wrong name: they are noises made by a computer, and StemSight says that it does not know them.
- The other unexplained sounds in `fast` are the beginnings of bass notes that were found late. They are reported because no note covers
  them, which is what the accounting is for.
- `fast` always has a residual of 0%, since its filters give every sound to some stem. There, only the comparison of tracks and events
  ([step 2](ARCHITECTURE.md#step-2-the-events-explain-the-tracks)) finds unknown sounds.
- A negative residual means that the stems together are slightly louder than the mix.

### Speech

A computer voice reading 158 words, without music or noise. Real speakers in real rooms are harder, and singing harder still.

| Recognizer | Model | Ready in | 46 s of speech in | Times real time | Word errors |
|---|---|---|---|---|---|
| `faster_whisper` | whisper-base-ct2 | 1 s | 3.8 s | 12.1 | 1 of 158 |
| `faster_whisper` | whisper-large-v3-turbo-ct2 | 13 s | 23.7 s | 2.0 | 0 of 158 |
| `mlx_whisper` | whisper-large-v3-turbo-mlx | 6 s | 2.2 s | 21.6 | 0 of 158 |

The same large model is about eleven times as fast on the Mac's GPU as on its CPU. "Ready in" is the time to load it and warm it up.

## 2. Real songs

Nobody has written down every note of these songs, so there is nothing to score. What can be checked is the accounting, the speed and
whether the result is plausible. Each run goes from the file to the saved and verified project. The time is the lower of two runs.

| Song | Mode | Took | Tempo | Residual | Explained | Null test | Found | Mix faults |
|---|---|---|---|---|---|---|---|---|
| choice, 25 s | fast | 8 s | 136.0 BPM | 0.00% | 84.5% | passed | 179 hits, 127 notes, 7 chords, 1 sound, 50 unexplained | 1 masking |
| choice, 25 s | deep | 7 s | 68.0 BPM | 0.16% | 98.5% | passed | 137 hits, 57 notes, 1 sound, 21 unexplained | none |
| vibeace, 61 s | fast | 20 s | 130.1 BPM | 0.00% | 81.9% | passed | 370 hits, 373 notes, 21 chords, 5 sounds, 98 unexplained | 2 true peak, 2 masking |
| vibeace, 61 s | deep | 20 s | 130.3 BPM | 1.13% | 89.7% | passed | 338 hits, 509 notes, 8 chords, 4 sounds, 76 unexplained | 2 true peak, 1 masking |
| fishin, 133 s | fast | 55 s | 88.6 BPM | 0.00% | 98.6% | passed | 1265 hits, 1102 notes, 61 chords, 162 words, 5 sounds, 45 unexplained | 8 true peak, 1 masking |
| fishin, 133 s | deep | 108 s | 88.5 BPM | 0.20% | 99.4% | passed | 669 hits, 1851 notes, 53 chords, 164 words, 1 sound, 33 unexplained | 8 true peak |

**Explained** is the share of the sound that lies inside a note, a hit, a word or another event. The rest is not lost: it is listed as
unexplained, with its place, level and length.

- **Both modes found nearly the same tempo, except on `choice`.** There they differ by a factor of two, 136 and 68 BPM. Both fit the
  music, and StemSight does not say that the other one is possible.
- **`fast` reports more drum hits than `deep`,** 1265 against 669 in one song. The likely reason is that its filters send every sharp
  attack to the drums, also those of plucked strings.
- **The true peak findings** mean that the file rises above −1 dBTP between its samples. Lossy copies like these often peak higher than
  their original.
- **Real music finds bugs that clean synthetic sound does not.** These songs exposed a crash in the drum rules, and stray beats that
  shifted the bars. Both are fixed, and each has a synthetic test now.

The songs come from the [examples of librosa](https://librosa.org/doc/latest/recordings.html). StemSight does not contain them.

| Song | By | License |
|---|---|---|
| `choice` | "Choice" by Admiral Bob featuring Snowflake, reduced to drums and bass by Brian McFee | [CC BY-NC](https://creativecommons.org/licenses/by-nc/4.0/) |
| `vibeace` | "Vibe Ace" by Kevin MacLeod | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `fishin` | "Let's Go Fishin'" by Karissa Hobbs | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

## 3. What nobody has measured yet

- **Notes, chords, drum hits and words of real songs** against a trusted transcription. That needs recordings with annotations and a
  suitable license.
- **How clean the stems are** compared with other tools. `deep` uses HTDemucs as it is, so its published results apply to the stems
  before StemSight moves melody and sound effects into tracks of their own.
- **Windows, Linux, NVIDIA GPUs and Intel Macs.**
