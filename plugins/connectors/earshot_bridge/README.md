# earshot_bridge

Lets agents that use `stemsight mcp` judge and make sounds with [Earshot](https://github.com/Leonxlnx/earshot) by
[@Leonxlnx](https://github.com/Leonxlnx) (MIT). Earshot is a separate program. You install it yourself, and StemSight
contains none of its code:

```bash
uv tool install "earshot[listen] @ git+https://github.com/Leonxlnx/earshot"
```

The package called `earshot` on PyPI is **another project**. StemSight never installs either of them.

| Tool | Runs | Gives |
|---|---|---|
| `earshot_status` | `earshot doctor --json` | Whether Earshot is there and what it can do. Also answers when it is not |
| `earshot_realness` | `earshot realness FILE --json` | How likely the mix or a track is a real recording |
| `earshot_render_sfx` | `earshot make WORDS --json` | New WAV files in the `renders/` folder of the project |

- Making sounds needs no model. Judging them needs Earshot's models, about 1.1 GB, which you fetch with `earshot doctor --fetch`.
- Scores of separated tracks come with a warning, because separation leaves artifacts of its own.
- New sounds never go among the captured stems, so the audit of the recording stays true.
- Earshot runs offline and does not get your API keys. Its `llm` command, which uploads audio, is never used.
- It is looked for in `PATH`, in `~/.local/bin` and next to StemSight's own Python. For any other place, start the server with
  `stemsight mcp --set earshot_path=/full/path/to/earshot`.
