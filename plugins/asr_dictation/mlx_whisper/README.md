# mlx_whisper

Turns speech and singing into words with OpenAI's Whisper large-v3-turbo on the GPU of an Apple Silicon Mac. Nothing leaves your
computer. `--quality deep` prefers it over [faster_whisper](../faster_whisper/README.md).

```bash
pip install 'stemsight[asr-mlx]'
stemsight analyze talk.wav --quality deep
```

**Needs** a Mac with Apple Silicon and a 1.6 GB model, which StemSight downloads after asking.

**Speed.** On an Apple M6 it transcribed 46 seconds of speech in 3.9 s, about 11 times faster than the same model on the CPU.
Other programs were busy during that test.

**License.** Whisper and mlx-whisper are MIT. The page of the converted model does not repeat the license.

**What to expect**

- Lyrics are harder than speech, and more often wrong.
- It uses up to 2.2 GB of memory while it runs and frees it afterwards.
- Words without a voice behind them are dropped, and word times are corrected, just as with `faster_whisper`.
