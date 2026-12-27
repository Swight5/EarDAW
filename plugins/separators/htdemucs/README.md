# htdemucs

Splits a mix into drums, bass, vocals and everything else with HTDemucs v4, a neural network by Meta. `--quality deep` uses it.

```bash
pip install 'stemsight[deep]'
stemsight analyze song.wav --quality deep
```

**Needs** PyTorch and an 84 MB model, which StemSight downloads after asking. It runs on Apple Silicon (MPS), NVIDIA (CUDA) or the
CPU. So far it has been tested on Apple Silicon only. Intel Macs cannot run it, because Demucs has no NumPy 2 build there.

**License.** The Demucs code is MIT. Its authors do not say which license the weights have, so StemSight never ships them and
records that gap in every project under `provenance`. If this matters for your work, ask the authors.

**What to expect**

- Stems hold faint copies of each other. StemSight reports how much under `bleed_pct`.
- "Everything else" is one stem. StemSight splits melody and sound effects off it afterwards.
- When memory runs out, StemSight tries again with chunks half and then a quarter as long, then on the CPU, and finally
  with [dsp_hpss](../dsp_hpss/README.md). Measured on the CPU with a 16 s test song, the three chunk lengths needed about
  1.3, 0.7 and 0.3 GB, and the shorter ones cost 0.5 to 1.3 dB of separation quality. On Apple Silicon PyTorch reserves about
  1.2 GB whatever the chunk length, so there it is the step to the CPU that helps.
