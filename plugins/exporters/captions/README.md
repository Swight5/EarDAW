# captions

Writes what was said and sung as subtitles. The words come from the final transcript, which is made from the vocals alone when a
recording has music in it.

```bash
stemsight export talk.stemsight --format captions -o captions
```

| File | Holds |
|---|---|
| `captions.srt` | Subtitles of at most two lines of 42 letters, for video editors and players |
| `captions.vtt` | The same as WebVTT, for the web. Every word carries its time, so it can light up when it is said |
| `words.srt` | One subtitle for each word |

- Subtitles end after a sentence, a pause, or six seconds.
- Quick guesses from a recording that still runs are left out, and a project without finished words gives an error.
- Signs that players take for commands, such as `<` and `{`, are replaced or escaped, because anybody can say anything.
