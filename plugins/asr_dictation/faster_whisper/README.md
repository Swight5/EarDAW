# faster_whisper

Turns speech and singing into words with OpenAI's Whisper, on the CPU or an NVIDIA GPU. Nothing leaves your computer.

```bash
pip install 'stemsight[asr]'
stemsight analyze talk.wav
```

**Needs** a model, which StemSight downloads after asking: Whisper base (148 MB) for `--quality fast`, or Whisper large-v3-turbo
(1.6 GB) for `deep`. To choose another way round, add `--set asr_model=whisper-large-v3-turbo-ct2` or `whisper-base-ct2`.

**License.** Code and models are MIT. This package also installs PyAV, whose downloads contain GPL parts of FFmpeg. That matters if you
ship a product with it. See [THIRD_PARTY_LICENSES.md](../../../THIRD_PARTY_LICENSES.md).

**Speed on an Apple M6**, transcribing 46 seconds read by a macOS voice while other programs were busy:

| Model | Runs on | Time | Against real time |
|---|---|---|---|
| base | CPU | 4.2 s | 11× faster |
| large-v3-turbo | CPU | 43.6 s | about as fast |
| large-v3-turbo, with [mlx_whisper](../mlx_whisper/README.md) | GPU | 3.9 s | 12× faster |

On a Mac, the GPU cannot help this plugin. Use `mlx_whisper` there for the large model.

**What to expect**

- Lyrics are harder than speech, and more often wrong.
- Whisper can invent words in silence. StemSight drops every word that has no voice behind it and says so in the diagnostics.
- Word times are corrected against the sound itself, because Whisper starts words up to half a second early.
