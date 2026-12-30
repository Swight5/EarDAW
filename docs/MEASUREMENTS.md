# Measurements

How accurate and how fast EarDAW is, and what nobody has measured yet. Every table comes from one command:

```bash
uv run python tools/measure.py beats drums rooms songs planted demo speech passes live real
```

Measured on 2026-12-27, and live listening on 2026-12-29, with version 0.1.0.dev0 on a Mac with an Apple M6, 12 cores
and 32 GB, macOS 27.2.1, Python 3.12. Other programs were busy at the same time, so the times are upper limits. No other kind of computer has been tested yet.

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

- All of them were reported. None got a wrong name: they are noises made by a computer, and EarDAW says that it does not know them.
- The other unexplained sounds in `fast` are the beginnings of bass notes that were found late. They are reported because no note covers
  them, which is what the accounting is for.
- `fast` always has a residual of 0%, since its filters give every sound to some stem. There, only the comparison of tracks and events
  ([step 2](ARCHITECTURE.md#step-2-the-events-explain-the-tracks)) finds unknown sounds.
- A negative residual means that the stems together are slightly louder than the mix.

### The demo, heard from its mix alone

The project of `eardaw demo` holds what the program played, so it is right by definition. This is what an analysis finds in the same song,
`demo.wav`, without knowing the answers. It has more going on at once than the songs above, and that shows.

| Mode | BPM (104) | Chords right | Kick F1 | Snare F1 | Hi-hat F1 | Bass notes F1 | Words wrong | Effects reported | Mix faults |
|---|---|---|---|---|---|---|---|---|---|
| fast | 104.0 | 21 of 24 | 0.86 | 0.58 | 0.98 | 0.32 | 6 of 11 | 1 of 4 | masking, from 34.6 to 36.5 s; masking, from 43.8 to 45.8 s |
| deep | 104.0 | 22 of 24 | 1.00 | 0.64 | 0.99 | 0.72 | 5 of 11 | 0 of 4 | masking, from 27.7 to 29.6 s; masking, from 32.3 to 45.8 s |

- **The planted mix fault is found.** The bass sits on the kick from 27.7 to 46.2 s. `deep` reports most of that time, `fast` only two short parts.
- **The wrong chords have the right name and a wrong bass note,** for example G/D instead of G.
- **Half of the snares are missing.** In the chorus, each one falls on a kick, and only the kick is reported.
- **Quiet effects under loud music get lost in the stems.** A whoosh, a boom and a bell at -35 to -40 dBFS were not reported by `deep`. The sound that
  nothing should explain, at -26 dBFS, was taken for snare hits. Its energy is in the drum stem, so the sum is still right, but the name is wrong.
  The one that `fast` reports has no name and lies in the bass, so it may be luck.
- **The robot voice is hard to understand.** "Can you hear me" was heard as "can you feel me".

### Speech

A computer voice reading 158 words, without music or noise. Real speakers in real rooms are harder, and singing harder still.

| Recognizer | Model | Ready in | 46 s of speech in | Times real time | Word errors |
|---|---|---|---|---|---|
| `faster_whisper` | whisper-base-ct2 | 1 s | 3.8 s | 12.1 | 1 of 158 |
| `faster_whisper` | whisper-large-v3-turbo-ct2 | 13 s | 23.7 s | 2.0 | 0 of 158 |
| `mlx_whisper` | whisper-large-v3-turbo-mlx | 6 s | 2.2 s | 21.6 | 0 of 158 |

The same large model is about eleven times as fast on the Mac's GPU as on its CPU. "Ready in" is the time to load it and warm it up.

## 2. Listening live

Synthetic sound again, played into the live path by a simulated sound device. **No real microphone has been measured yet.**

### One window

Every model has been opened and used once before the clock starts. The speech recognizer is `faster_whisper` with Whisper base for `fast`,
and `mlx_whisper` with large-v3-turbo for `deep`. Stems in `deep` come from HTDemucs through the `demucs` package, on the Mac's GPU.

| Pass | Window | Runs | Median, s | 95%, s | Longest, s |
|---|---|---|---|---|---|
| A | 2 s | 40 | 0.111 | 0.332 | 0.493 |
| B, fast, with words | 12 s | 6 | 4.87 | 6.51 | 6.80 |
| B, deep, with words | 12 s | 6 | 8.17 | 9.20 | 9.22 |

**These times depend on what else the computer is doing.** Many other programs were busy here. On the same day, the median for `deep` was
4.5 s at a quieter moment, 5.8 s in between and 8.2 s in the table. Pass B keeps up with the sound as long as a window takes less than about
9 s. Above that it falls behind while recording, and catches up after you stop.

The step from one window to the next follows from this: 1.25 times the median of the last five windows, within 6 and 9 s. 6 s gives the
full overlap of 50%, and 9 s still leaves 3 s for joining two windows.

### A whole recording

A song of 40 s with nine spoken words, in real time.

| Mode | Drafts after | Live words after | One window of Pass B | Furthest behind | Done after the end | Lost | Null test |
|---|---|---|---|---|---|---|---|
| fast | 0.6 s, 95% within 0.9 s | 1.2 s, 95% within 1.6 s | 5.5 s, 95% within 7.3 s | 9.5 s | 12.9 s | 0 s | passed |
| deep | 0.5 s, 95% within 0.8 s | 1.0 s, 95% within 1.5 s | 6.6 s, 95% within 10.7 s | 13.4 s | 11.2 s | 0 s | passed |

The same recording analyzed as a file, for comparison:

| Mode | Heard | Kick F1 | Snare F1 | Hi-hat F1 | Chords right | Word errors |
|---|---|---|---|---|---|---|
| fast | live | 0.91 | 0.95 | 0.94 | 100% | 1 of 9 |
| fast | as a file | 0.89 | 0.96 | 0.95 | 100% | 1 of 9 |
| deep | live | 1.00 | 0.99 | 1.00 | 100% | 0 of 9 |
| deep | as a file | 1.00 | 0.99 | 1.00 | 100% | 0 of 9 |

"Drafts after" counts from the hit itself to the moment it is in the project, and "live words after" from the end of a word. "Done after
the end" is the wait between the end of the sound and the locked project.

### Long recordings

Half an hour of one channel at 44.1 kHz, about 24,500 events, passed through everything but the models: one real window from `fast` was
repeated until the time was full. This tests the bookkeeping, the disk and the closing measurements. It does **not** test half an hour of
recognition, and it ran faster than real time.

| Length | Memory while recording | Closing measurements | Memory for them | Null test |
|---|---|---|---|---|
| 9 min | 0.7 GB | 49 s | 3.3 GB | passed |
| 30 min | 0.9 GB | 204 s, with other tests running | 6.0 GB | passed |

**The closing measurements of a long recording need a lot of memory**, and more with two channels. On a computer with 8 GB, set a shorter
limit with `--minutes`. Saving the half-hour project held up other threads for 87 ms at most; the ring buffer holds 10 s of sound.

### What was tried to make it faster

| Idea | Before and after | Verdict |
|---|---|---|
| Keep models open between windows | `deep` 6.3 s to 4.5 s, `fast` 4.7 s to 4.1 s, medians in the same run | Kept |
| Load and use every model once before the device opens | Longest pause of other threads: 217 ms to 20 ms. First Pass A: 1.7 s to 0.06 s | Kept |
| A separate process for Pass B | Not built. With warm models, 20 ms is far below what the 10 s ring buffer can take | Not needed |
| Beat grid without comparing every beat with every other one | Half an hour of beats: 207 MB to under 1 MB, and 1.9 s to 0.12 s for numbering them. Memory while recording: 3.1 GB to 0.9 GB. Same result for 600 random beat lists | Kept |
| Track measurements in pieces, one stem in memory at a time | 9 min: 58 s to 49 s, and 3.8 GB to 3.3 GB | Kept |
| Set old objects aside, so that Python does not search them for garbage | Those searches took 100 to 290 ms each with 24,500 events; now each covers one window | Kept |
| Collect garbage after every window to save memory | No change: the memory went to the beat grid | Dropped as a reason |

### Wake phrase

"Okay studio" and a request, spoken by five macOS voices, and other sentences by the same voices.

| Phrase | Found | False alarms in 22 other sentences, 5 voices each |
|---|---|---|
| **okay studio** | 15 of 15 | 0 of 110 |
| hey studio | 15 of 15 | 3 of 110, all of them "hey, study hours are over" |
| hey EarDAW | 0 of 30 | 0 of 70, with 14 sentences |

"Hey EarDAW" was tried in two spellings of what the voices say. The detector takes it for "hey, your door", which people really say, so the name of the
program is not the phrase. "Okay studio" also never fired in 20 s of noise. Real people, accents and rooms have not been tested.

## 3. Real songs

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
  music, and EarDAW does not say that the other one is possible.
- **`fast` reports more drum hits than `deep`,** 1265 against 669 in one song. The likely reason is that its filters send every sharp
  attack to the drums, also those of plucked strings.
- **The true peak findings** mean that the file rises above −1 dBTP between its samples. Lossy copies like these often peak higher than
  their original.
- **Real music finds bugs that clean synthetic sound does not.** These songs exposed a crash in the drum rules, and stray beats that
  shifted the bars. Both are fixed, and each has a synthetic test now.

The songs come from the [examples of librosa](https://librosa.org/doc/latest/recordings.html). EarDAW does not contain them.

| Song | By | License |
|---|---|---|
| `choice` | "Choice" by Admiral Bob featuring Snowflake, reduced to drums and bass by Brian McFee | [CC BY-NC](https://creativecommons.org/licenses/by-nc/4.0/) |
| `vibeace` | "Vibe Ace" by Kevin MacLeod | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `fishin` | "Let's Go Fishin'" by Karissa Hobbs | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

## 4. The studio

Measured on 2026-12-29 with the song of `eardaw demo`, seven tracks and 55 s, in Chrome without a window, 1440 by 900 pixels:

```bash
uv run python tools/check_studio.py
```

| What | Result |
|---|---|
| Pictures a second while playing, with all meters | 60.0 over 12 s, none late |
| The same while zooming in and out | 59.8 and 60.0 over 6 s, one picture late by 17 ms |
| From a click to hearing the new place, while a long loop is loading | 89 ms typically, 148 ms at worst in 24 tries. The sound device's own delay of 24 ms comes on top |
| All tracks played together, against the recording | Largest difference 0.00000006 |
| The seam of a loop that cuts through a held chord | No jump beyond those of the chord itself. Without the fade of 8 ms, the same check finds one 27 times as large |

60 is the most that this screen setting can show. A computer without a graphics chip will be slower, and nobody has measured one.

## 5. What nobody has measured yet

- **Notes, chords, drum hits and words of real songs** against a trusted transcription. That needs recordings with annotations and a
  suitable license.
- **A real microphone.** All live results come from a simulated sound device. How often a real one loses sound, and how well speech is
  understood across a room, is unknown.
- **More than about a minute of live listening with the models running.** Longer recordings were only tested with one window repeated, as
  described above. The time limit is 30 minutes by default.
- **How clean the stems are** compared with other tools. `deep` uses HTDemucs as it is, so its published results apply to the stems
  before EarDAW moves melody and sound effects into tracks of their own.
- **Speed and quality on Windows, Linux, NVIDIA GPUs and Intel Macs.** CI runs the tests on Linux, but it measures nothing there.
