# spectral_rules

Describes the shape of a sound with five simple rules and no model: `Impact`, `Tone`, `Rumble`, `Hiss` or `Noise`.

It is always on. It only describes: a sound that is just an "Impact" stays `unclassified`, with the shape as a hint in
`nearest_tags`. That is what `describes_shape_only = True` does.

| Label | Rule, checked in this order |
|---|---|
| `Impact` | 85% of the energy arrives in less than 0.2 s |
| `Tone` | The strongest 2% of the spectrum hold more than 70% of the energy |
| `Rumble` | The spectrum centers below 150 Hz |
| `Hiss` | It centers above 7 kHz, with less than 5% of the energy below 2 kHz |
| `Noise` | Anything else |

This is the shortest real classifier in the repository, so it is a good one to copy.
