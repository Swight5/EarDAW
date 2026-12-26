# dsp_hpss

Splits a mix into drums, bass and everything else with filters alone. There is no model to download, it needs no GPU, and it
gives the same result every time. `--quality fast` uses it, and `deep` falls back to it when no neural separator works.

```bash
stemsight analyze song.wav --separator dsp_hpss
```

**How it works.** Steady sounds draw horizontal lines in a spectrogram and sudden ones vertical lines, so median filters pull
them apart (Fitzgerald 2010). Kick drums defeat the usual filters: they last too long to look sudden and are too narrow to look
broadband. Below 250 Hz, "steady" therefore means a level that holds for 150 ms. Steady sound below about 145 Hz becomes bass.

**What to expect**

- It has no vocal stem. A voice over music is still transcribed, from the full mix, but it cannot be played alone.
- Stems are rough: plucked notes leak into the drums, and low piano notes into the bass.
- Every sound goes to some stem, so the residual is always about 0%. Sounds that no event explains are found by the
  [coverage check](../../../docs/ARCHITECTURE.md#2-how-every-sound-is-accounted-for) instead.
