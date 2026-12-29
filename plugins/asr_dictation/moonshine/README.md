# moonshine

Writes down English words while someone is still speaking. `stemsight listen` uses it for the first, quick transcript. Whisper replaces
that a few seconds later with a better one. Nothing leaves your computer.

```bash
pip install 'stemsight[live]'
stemsight listen
```

**Needs** the Moonshine tiny model for English, 44 MB, which StemSight downloads after asking.

**License.** The English model is MIT. It runs in [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), which is Apache-2.0. No PyTorch
and no GPL code is involved. See [THIRD_PARTY_LICENSES.md](../../../THIRD_PARTY_LICENSES.md).

**What to expect**

- **It listens again and again, not word by word.** The Python interface of sherpa-onnx offers Moonshine only for finished clips. So the
  plugin decodes the phrase from its beginning each time more of it arrives. For 2 to 4 seconds of speech that takes about 20 to 45 ms on
  an Apple M6.
- **Word times are estimates.** Moonshine gives none, so words are spread over the phrase by their length and marked `estimated`.
- **It invents words in noise.** StemSight therefore calls it only where Silero VAD hears a voice, and shows a word only after two
  decodings in a row agree on it.
- **English only.** For another language, or without this plugin, words simply appear later, from Whisper.
