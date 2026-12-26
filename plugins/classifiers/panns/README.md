# panns

Names everyday sounds: door, rain, siren, applause and 523 other labels from AudioSet. The 8.5 MB network
(PANNs MobileNetV2) ships with StemSight and runs on the CPU.

It is always on. There is nothing to set up.

**License.** The weights are CC BY 4.0, by Qiuqiang Kong and others. See
[THIRD_PARTY_LICENSES.md](../../../THIRD_PARTY_LICENSES.md).

**What to expect**

- It learned from short online videos, so confidence is a hint and not a probability. StemSight uses a label as a name from 0.25.
- It sometimes hears a voice in instrumental music.
- It guesses whether a voice is a man, a woman, a child or a machine, and gets it wrong: it took a person reading aloud for a
  speech synthesizer. StemSight reports all of them as
  "Speech" or "Singing".
- Amid music, StemSight ignores labels such as "Telephone" or "Heart murmur", because there a lone tone is nearly always a note.
